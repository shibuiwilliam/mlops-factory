"""S02: prediction reservation, durable completion, idempotent replay, bundle references, events.

Most checks run the real app in-process (Starlette TestClient) on a real `.factory/control.sqlite`
in tmp_path; the observation side always uses its own SQLite connection, so it sees only what is
committed. The resumed-reservation check kills a real worker process mid-inference. ToyPredictor
subclasses stand in for case models (they count their calls; they never write inputs anywhere).
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import re
import socket
import sqlite3
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from starlette.testclient import TestClient

from mlops_factory.canonical import digest_json
from mlops_factory.interfaces.predictor import InvalidInput, ToyPredictor
from mlops_factory.paths import FactoryPaths
from mlops_factory.serving import worker as worker_mod
from mlops_factory.serving.app import InferenceOutcome, RecordUnavailable, create_app
from mlops_factory.serving.events import (
    ExportError,
    events_dir,
    export_events,
    read_events,
)
from mlops_factory.serving.loader import LoadedCandidate
from mlops_factory.serving.records import (
    MAX_SUMMARY_FIELDS,
    BundleInUse,
    PredictionStore,
    RecordDigester,
    ReleaseMismatch,
    ReleaseRef,
    bundle_summary_fields,
    declared_numeric_fields,
    ensure_not_referenced,
    feature_summary,
    inflight_references,
)

C1 = "sha256:" + "a1" * 32
C2 = "sha256:" + "b2" * 32
ARTIFACT = "sha256:" + "cd" * 32
BUNDLE = "sha256:" + "ef" * 32
PREDICT = "/v1/predict"
IDENT = re.compile(r"^[a-z0-9][a-z0-9_.:\-]{0,127}$")


# ------------------------------------------------------------------------------------ helpers


class Counting(ToyPredictor):
    """ToyPredictor that counts predict calls and can run a hook during inference."""

    def __init__(self, candidate: str = C1, *, delay_s: float = 0.0) -> None:
        super().__init__(candidate, delay_s=delay_s)
        self.calls = 0
        self.hook: Callable[[Sequence[Mapping[str, Any]]], None] | None = None
        self._lock = threading.Lock()

    def predict(self, records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        with self._lock:
            self.calls += 1
        if self.hook is not None:
            self.hook(records)
        return super().predict(records)


def release_of(
    p: ToyPredictor, bundle: str | None = BUNDLE, fields: Sequence[str] = ToyPredictor.FIELDS
) -> ReleaseRef:
    return ReleaseRef.single(p.info, artifact_digest=ARTIFACT, bundle=bundle, summary_fields=fields)


def open_store(
    root: Path, p: ToyPredictor, *, fields: Sequence[str] = ToyPredictor.FIELDS, **kw: Any
) -> PredictionStore:
    kw.setdefault("timeout_s", 10.0)
    return PredictionStore.open(FactoryPaths(root).control_db, release_of(p, fields=fields), **kw)


def client(app: Any) -> TestClient:
    return TestClient(app, base_url="http://127.0.0.1")


def connect_db(root: Path) -> sqlite3.Connection:
    """An observer connection of its own (sees committed state only; usable from any thread)."""
    conn = sqlite3.connect(FactoryPaths(root).control_db, timeout=10, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


@contextlib.contextmanager
def db(root: Path) -> Iterator[sqlite3.Connection]:
    conn = connect_db(root)
    try:
        yield conn
    finally:
        conn.close()


def row(root: Path, key: str) -> dict[str, Any] | None:
    with db(root) as conn:
        r = conn.execute("SELECT * FROM prediction_requests WHERE idempotency_key=?", (key,)).fetchone()
    return dict(r) if r is not None else None


def events_of(root: Path, key: str) -> list[dict[str, Any]]:
    with db(root) as conn:
        rows = conn.execute(
            "SELECT event_json FROM prediction_events WHERE idempotency_key=? ORDER BY seq", (key,)
        ).fetchall()
    return [json.loads(r["event_json"]) for r in rows]


def records(n: int, base: float = 0.5) -> list[dict[str, Any]]:
    return [{"x": base + i, "y": -0.25 * i} for i in range(n)]


def post(c: TestClient | httpx.Client, recs: list[dict[str, Any]], key: str | None = None, **h: str) -> Any:
    headers = dict(h)
    if key is not None:
        headers["Idempotency-Key"] = key
    return c.post(PREDICT, json={"records": recs}, headers=headers)


def _wait_until(cond: Callable[[], bool], timeout: float = 30.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if cond():
            return
        time.sleep(0.02)
    raise AssertionError("condition not reached in time")


# ------------------------------------------------------------------------------------ S02-S1


def test_success_is_recorded_before_response(tmp_path: Path) -> None:
    p = Counting()
    seen: list[dict[str, Any]] = []

    def observe_reservation(recs: Sequence[Mapping[str, Any]]) -> None:
        # inside predict: the reservation must already be committed (separate connection)
        with db(tmp_path) as conn:
            seen.extend(dict(r) for r in conn.execute("SELECT * FROM prediction_requests"))

    p.hook = observe_reservation

    class SlowAfterCommit(PredictionStore):
        committed_at: float | None = None

        def record(self, outcome: Any) -> None:
            super().record(outcome)
            self.committed_at = time.monotonic()
            time.sleep(0.3)  # the response must wait for the record call to return

    store = SlowAfterCommit.open(FactoryPaths(tmp_path).control_db, release_of(p), timeout_s=10.0)
    recs = records(3)
    with client(create_app(p, warm_up=False, recorder=store)) as c:
        r = post(c, recs, key="client-key-1", **{"X-Request-ID": "req-s02-1"})
        received = time.monotonic()
        assert r.status_code == 200, r.text

        # committed (and visible to another connection) before the response arrived
        assert store.committed_at is not None and received - store.committed_at >= 0.3
        stored = row(tmp_path, "client-key-1")
        assert stored is not None and stored["state"] == "ok" and stored["last_status"] == "ok"
        assert bytes(stored["response_body"]) == r.content
        assert stored["latency_ms"] > 0 and stored["attempt"] == 1
        assert r.headers["idempotency-key"] == "client-key-1"
        assert r.headers["x-prediction-id"] == stored["attempt_id"]

        # the reservation existed before inference, with key, input digest, release and route
        [before] = seen
        assert before["idempotency_key"] == "client-key-1" and before["state"] == "reserved"
        keyed = RecordDigester.for_paths(FactoryPaths(tmp_path)).request_digest(recs)
        assert before["input_digest"] == keyed != digest_json(recs) and before["n_records"] == 3
        assert before["release_id"] == "rel-" + C1.removeprefix("sha256:") and before["candidate"] == C1
        assert before["route_generation"] == 0 and before["bundle"] == BUNDLE
        assert json.loads(before["assignment_json"]) == {
            "experiment_id": None,
            "subject_id": None,
            "arm": None,
            "probability": None,
        }
        assert before["response_body"] is None and before["request_id"] == "req-s02-1"

        # one ok event per record, the outputs the client received
        evs = events_of(tmp_path, "client-key-1")
        assert [e["status"] for e in evs] == ["ok"] * 3
        assert [e["output"] for e in evs] == r.json()["predictions"] == ToyPredictor(C1).predict(recs)
        assert [e["prediction_id"] for e in evs] == [f"{stored['attempt_id']}.{i}" for i in range(3)]
        assert {e["release_id"] for e in evs} == {before["release_id"]}
        assert {e["route_generation"] for e in evs} == {0} and {e["request_id"] for e in evs} == {"req-s02-1"}

        # no key from the client: one is generated, returned and stored; a quoted key is accepted
        r = post(c, recs)
        key = r.headers["idempotency-key"]
        assert r.status_code == 200 and key.startswith("ik-")
        assert row(tmp_path, key)["state"] == "ok"
        r = c.post(PREDICT, json={"records": recs}, headers={"Idempotency-Key": '"quoted-key-2"'})
        assert r.status_code == 200 and r.headers["idempotency-key"] == "quoted-key-2"

        # a malformed or repeated key is refused before anything is reserved or inferred
        calls = p.calls
        for headers in (
            [("Idempotency-Key", "bad key!")],
            [("Idempotency-Key", "x" * 129)],
            [("Idempotency-Key", "k-a"), ("Idempotency-Key", "k-b")],
        ):
            r = c.post(
                PREDICT,
                content=json.dumps({"records": recs}),
                headers=[*headers, ("Content-Type", "application/json")],
            )
            assert r.status_code == 400 and r.json()["error"] == "invalid_idempotency_key"
        assert p.calls == calls
        assert row(tmp_path, "k-a") is None and row(tmp_path, "k-b") is None
    store.close()


# ------------------------------------------------------------------------------------ S02-S2


def test_same_key_same_input_returns_same_prediction(tmp_path: Path) -> None:
    class Drifting(Counting):
        """Every call answers differently: a re-inference could never return the same body."""

        def predict(self, recs: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
            out = super().predict(recs)
            return [dict(o, call=self.calls) for o in out]

    p = Drifting()
    store = open_store(tmp_path, p)
    recs = records(4)
    with client(create_app(p, warm_up=False, recorder=store)) as c:
        first = post(c, recs, key="same-key")
        assert first.status_code == 200 and p.calls == 1

        # the same input with other JSON formatting (key order, spacing) is the same input
        same = json.dumps({"records": [{"y": r["y"], "x": r["x"]} for r in recs]}, indent=2)
        for _ in range(3):
            r = c.post(
                PREDICT,
                content=same,
                headers={"Idempotency-Key": "same-key", "Content-Type": "application/json"},
            )
            assert r.status_code == 200 and r.content == first.content  # byte for byte
            assert r.headers["idempotent-replayed"] == "true"
            assert r.headers["x-prediction-id"] == first.headers["x-prediction-id"]
        assert p.calls == 1  # never re-inferred

        # the key with another input: 409, nothing inferred or changed
        for other in (records(4, base=9.0), records(3), [*recs, {"x": 0, "y": 0}]):
            r = post(c, other, key="same-key")
            assert r.status_code == 409 and r.json()["error"] == "idempotency_key_reused"
            assert "predictions" not in r.json()
        assert p.calls == 1
        stored = row(tmp_path, "same-key")
        assert (
            stored is not None and bytes(stored["response_body"]) == first.content and stored["attempt"] == 1
        )

        # replays and refusals add no event; the identity is the key, not the input
        assert len(events_of(tmp_path, "same-key")) == 4
        again = post(c, recs, key="other-key")
        assert again.status_code == 200 and p.calls == 2 and again.content != first.content
    store.close()


# ------------------------------------------------------------------------------------ S02-S3


def test_record_failure_returns_503(tmp_path: Path) -> None:
    p = Counting()
    store = open_store(tmp_path, p, record_timeout_s=0.3)
    answered: list[tuple[str, int, bytes]] = []

    def send(c: TestClient, recs: list[dict[str, Any]], key: str) -> Any:
        t0 = time.monotonic()
        r = post(c, recs, key=key)
        answered.append((key, r.status_code, r.content))
        assert time.monotonic() - t0 < 5.0  # the record write is bounded (0.3 s), not 15 s
        return r

    blocker = connect_db(tmp_path)
    blocker.isolation_level = None
    with client(create_app(p, warm_up=False, recorder=store)) as c:
        assert send(c, records(1), "warm").status_code == 200

        # 1. the control database is locked by another writer before the request: no reservation,
        #    so no inference and no prediction
        blocker.execute("BEGIN IMMEDIATE")
        r = send(c, records(2), "locked-before")
        blocker.execute("ROLLBACK")
        assert r.status_code == 503 and r.json()["error"] == "record_unavailable"
        assert "predictions" not in r.json() and p.calls == 1
        assert row(tmp_path, "locked-before") is None

        # 2. it becomes unavailable during inference: the prediction is withheld
        p.hook = lambda recs: blocker.execute("BEGIN IMMEDIATE")
        r = send(c, records(2), "locked-during")
        p.hook = None
        blocker.execute("ROLLBACK")
        assert r.status_code == 503 and r.json()["error"] == "record_unavailable"
        assert "predictions" not in r.json() and p.calls == 2
        left = row(tmp_path, "locked-during")
        assert left is not None and left["state"] == "reserved" and left["response_body"] is None
        assert events_of(tmp_path, "locked-during") == []
        # the reservation is resumable: the resend runs attempt 2 and is recorded once
        r = send(c, records(2), "locked-during")
        assert r.status_code == 200 and p.calls == 3
        done = row(tmp_path, "locked-during")
        assert done is not None and done["state"] == "ok" and done["attempt"] == 2
        evs = events_of(tmp_path, "locked-during")
        assert [e["prediction_id"] for e in evs] == [f"{r.headers['x-prediction-id']}.{i}" for i in range(2)]

        # 3. disk full (SQLITE_FULL) while the completion is written
        def fill_disk(recs: Sequence[Mapping[str, Any]]) -> None:  # no page may be added any more
            pages = store.conn.execute("PRAGMA page_count").fetchone()[0]
            store.conn.execute(f"PRAGMA max_page_count={pages}")

        p.hook = fill_disk
        r = send(c, records(64), "disk-full")
        p.hook = None
        store.conn.execute("PRAGMA max_page_count=1073741823")
        assert r.status_code == 503 and r.json()["error"] == "record_unavailable"
        full = row(tmp_path, "disk-full")
        assert full is not None and full["state"] == "reserved" and events_of(tmp_path, "disk-full") == []
        assert send(c, records(64), "disk-full").status_code == 200
        assert len(events_of(tmp_path, "disk-full")) == 64

        # 4. the COMMIT itself fails (a connection-local deferred constraint): 503, and the
        #    connection is not left inside a transaction - the resend is recorded
        store.conn.execute("CREATE TEMP TABLE parent (id INTEGER PRIMARY KEY)")
        store.conn.execute(
            "CREATE TEMP TABLE child (pid INTEGER REFERENCES parent(id) DEFERRABLE INITIALLY DEFERRED)"
        )
        store.conn.execute(
            "CREATE TEMP TRIGGER fail_commit AFTER INSERT ON main.prediction_events"
            " BEGIN INSERT INTO child VALUES (42); END"
        )
        r = send(c, records(1), "commit-fails")
        assert r.status_code == 503 and r.json()["error"] == "record_unavailable"
        assert row(tmp_path, "commit-fails")["state"] == "reserved"
        store.conn.execute("DROP TRIGGER temp.fail_commit")
        assert send(c, records(1), "commit-fails").status_code == 200

        # 5. the store's connection is gone (control stopped)
        store.conn.close()
        r = send(c, records(1), "closed")
        assert r.status_code == 503 and r.json()["error"] == "record_unavailable"
    blocker.close()

    # every 200 the client received is recorded with exactly that body; no 503 left a success
    with db(tmp_path) as conn:
        ok = {
            r["idempotency_key"]: bytes(r["response_body"])
            for r in conn.execute(
                "SELECT idempotency_key, response_body FROM prediction_requests WHERE state='ok'"
            )
        }
    for key, status, body in answered:
        if status == 200:
            assert ok[key] == body
    assert set(ok) == {"warm", "locked-during", "disk-full", "commit-fails"}


def test_timeouts_and_errors_are_recorded_on_the_reservation(tmp_path: Path) -> None:
    """A 504, a predictor failure and a failure after the 504 never reach the success seam; they
    are recorded on the reservation (no outputs) and a resend runs the next attempt."""
    p = Counting(delay_s=1.0)
    store = open_store(tmp_path, p, timeout_s=0.3, record_timeout_s=0.2)
    app = create_app(p, warm_up=False, timeout_s=0.3, recorder=store)
    with client(app) as c:
        r = post(c, records(2), key="slow-key")
        assert r.status_code == 504 and r.json()["error"] == "timeout"
        _wait_until(lambda: app.state.serving.slots.in_use == 0)
        timed_out = row(tmp_path, "slow-key")
        assert timed_out is not None and timed_out["state"] == "failed" and timed_out["response_body"] is None
        assert (timed_out["last_status"], timed_out["last_error"]) == ("error", "timeout")
        assert 250 <= timed_out["latency_ms"] < 1000  # the time until the 504, not the computation
        evs = events_of(tmp_path, "slow-key")
        assert [(e["status"], e["output"], e["feature_summary"]) for e in evs] == [
            ("error", {"error": "timeout"}, {})
        ] * 2

        # the resend runs attempt 2 (same release) and succeeds; attempt 1's events stay as they were
        p.delay_s = 0.0
        r = post(c, records(2), key="slow-key")
        assert r.status_code == 200 and r.headers["x-prediction-id"] != timed_out["attempt_id"]
        assert row(tmp_path, "slow-key")["attempt"] == 2
        assert [e["status"] for e in events_of(tmp_path, "slow-key")] == ["error", "error", "ok", "ok"]

        # a predictor failure before the timeout, and one after the 504 was sent
        def boom(recs: Sequence[Mapping[str, Any]]) -> None:
            raise RuntimeError("model failure")

        p.hook = boom
        assert post(c, records(1), key="boom-key").status_code == 500
        assert row(tmp_path, "boom-key")["last_error"] == "inference_failed"

        def late_boom(recs: Sequence[Mapping[str, Any]]) -> None:
            time.sleep(0.6)
            raise RuntimeError("model failure after the timeout")

        p.hook = late_boom
        assert post(c, records(1), key="late-key").status_code == 504
        _wait_until(lambda: app.state.serving.slots.in_use == 0)
        assert row(tmp_path, "late-key")["last_error"] == "timeout"  # what the client saw
        p.hook = None
    store.close()

    # a duplicate of a running request waits (up to timeout_s / 2), then gets 409 with Retry-After
    p = Counting(delay_s=2.0)
    store = open_store(tmp_path, p, timeout_s=3.0)
    with client(create_app(p, warm_up=False, timeout_s=3.0, max_concurrency=4, recorder=store)) as c:
        first: list[Any] = []
        t = threading.Thread(target=lambda: first.append(post(c, records(1), key="busy-key")))
        t.start()
        _wait_until(lambda: p.calls == 1)
        t0 = time.monotonic()
        dup = post(c, records(1), key="busy-key")
        assert dup.status_code == 409 and dup.json()["error"] == "request_in_progress"
        assert dup.headers["retry-after"] == "1" and 1.0 <= time.monotonic() - t0 < 2.5
        t.join(30)
        assert first[0].status_code == 200 and p.calls == 1
        assert post(c, records(1), key="busy-key").content == first[0].content
    store.close()


# ------------------------------------------------------------------------------------ S02-S5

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


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.fixture
def worker(tmp_path: Path) -> Iterator[Callable[..., tuple[subprocess.Popen[bytes], int, Path]]]:
    script = tmp_path / "records_launcher.py"
    script.write_text(LAUNCHER, encoding="utf-8")
    procs: list[subprocess.Popen[bytes]] = []

    def start(candidate: str, *, delay: float = 0.0) -> tuple[subprocess.Popen[bytes], int, Path]:
        port = _free_port()
        calls = tmp_path / f"calls-{port}.log"
        cmd = [sys.executable, str(script), "--port", str(port), "--candidate", candidate]
        cmd += ["--db", str(FactoryPaths(tmp_path).control_db), "--calls", str(calls), "--delay", str(delay)]
        env = {k: v for k, v in os.environ.items() if not k.startswith("FACTORY_CRASH")}
        log = (tmp_path / f"worker-{port}.log").open("wb")
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=tmp_path)
        log.close()
        procs.append(proc)
        deadline = time.monotonic() + 90
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", trust_env=False, timeout=2.0) as c:
            while time.monotonic() < deadline:
                assert proc.poll() is None, (tmp_path / f"worker-{port}.log").read_text()
                try:
                    if c.get("/readyz").status_code == 200:
                        return proc, port, calls
                except httpx.TransportError:
                    pass
                time.sleep(0.05)
        raise AssertionError("worker not ready")

    yield start
    for proc in procs:
        if proc.poll() is None:
            proc.kill()
        proc.wait(15)


def test_resumed_reservation_uses_reserved_release(
    tmp_path: Path, worker: Callable[..., tuple[subprocess.Popen[bytes], int, Path]]
) -> None:
    # worker A serves C1 and is killed in the middle of the inference for key K
    proc, port, calls = worker(C1, delay=30.0)
    recs = records(2)
    failures: list[BaseException] = []

    def send() -> None:
        try:
            with httpx.Client(base_url=f"http://127.0.0.1:{port}", trust_env=False, timeout=60) as c:
                post(c, recs, key="resume-key")
        except httpx.TransportError as exc:
            failures.append(exc)

    t = threading.Thread(target=send)
    t.start()
    _wait_until(lambda: calls.exists() and calls.read_text().count("predict") == 1)
    proc.kill()
    proc.wait(15)
    t.join(30)
    assert failures, "the killed worker must not have answered"
    left = row(tmp_path, "resume-key")
    assert left is not None and left["state"] == "reserved" and left["owner_pid"] == proc.pid
    r1 = "rel-" + C1.removeprefix("sha256:")
    assert left["release_id"] == r1 and left["candidate"] == C1

    # B serves another candidate (another release): it refuses the key and never runs it
    pb = Counting(C2)
    store_b = open_store(tmp_path, pb)
    with client(create_app(pb, warm_up=False, recorder=store_b)) as c:
        r = post(c, recs, key="resume-key")
        assert r.status_code == 409 and r.json()["error"] == "release_mismatch"
        assert r1 in r.json()["detail"] and "predictions" not in r.json()
        assert pb.calls == 0 and row(tmp_path, "resume-key")["attempt"] == 1
        fresh = post(c, recs, key="fresh-key")
        assert fresh.status_code == 200 and fresh.json()["candidate"] == C2 and pb.calls == 1
    store_b.close()

    # C serves the reserved release: it resumes the reservation as attempt 2 on C1
    pc = Counting(C1)
    store_c = open_store(tmp_path, pc)
    with client(create_app(pc, warm_up=False, recorder=store_c)) as c:
        r = post(c, recs, key="resume-key")
        assert r.status_code == 200 and r.json()["candidate"] == C1 and pc.calls == 1
        assert r.json()["predictions"] == ToyPredictor(C1).predict(recs)
    store_c.close()
    done = row(tmp_path, "resume-key")
    assert done is not None and done["state"] == "ok" and done["attempt"] == 2
    assert done["release_id"] == r1 and done["candidate"] == C1 and done["owner_pid"] == os.getpid()
    evs = events_of(tmp_path, "resume-key")
    assert len(evs) == 2 and {e["candidate"] for e in evs} == {C1} and {e["release_id"] for e in evs} == {r1}
    assert all(e["prediction_id"].startswith(done["attempt_id"] + ".") for e in evs)


def test_inflight_bundle_is_pinned(tmp_path: Path) -> None:
    paths = FactoryPaths(tmp_path)
    p = Counting(delay_s=1.0)
    store = open_store(tmp_path, p)
    other = "sha256:" + "99" * 32
    assert inflight_references(paths) == []
    with client(create_app(p, warm_up=False, recorder=store)) as c:
        result: list[Any] = []
        t = threading.Thread(target=lambda: result.append(post(c, records(1), key="pin-key")))
        t.start()
        _wait_until(lambda: p.calls == 1)
        # in flight: the reserved release's bundle and candidate may not be deleted
        [pin] = inflight_references(paths)
        assert (pin.candidate, pin.bundle, pin.reservations) == (C1, BUNDLE, 1)
        for digest in (BUNDLE, C1):
            with pytest.raises(BundleInUse):
                ensure_not_referenced(paths, digest)
        ensure_not_referenced(paths, other)
        t.join(30)
        assert result[0].status_code == 200
        assert inflight_references(paths) == []
        ensure_not_referenced(paths, BUNDLE)

        # a failed attempt may be resumed with its release: still referenced until it succeeds
        def fail_once(recs: Sequence[Mapping[str, Any]]) -> None:
            p.hook = None
            raise RuntimeError("transient failure")

        p.delay_s, p.hook = 0.0, fail_once
        r = post(c, records(1), key="retry-key")
        assert r.status_code == 500
        assert row(tmp_path, "retry-key")["state"] == "failed"
        with pytest.raises(BundleInUse):
            ensure_not_referenced(paths, BUNDLE)
        assert post(c, records(1), key="retry-key").status_code == 200
        ensure_not_referenced(paths, BUNDLE)

        # an abandoned reservation stays referenced until it expires; then it is not resumable
        def reject(recs: Sequence[Mapping[str, Any]]) -> None:
            raise InvalidInput([{"index": 0, "field": "x", "error": "rejected"}])

        p.hook = reject
        assert post(c, records(1), key="stale-key").status_code == 422
        assert row(tmp_path, "stale-key")["last_status"] == "rejected"
        later = PredictionStore.open(paths.control_db, release_of(p), clock=lambda: time.time() + 2 * 86400)
        assert later.expire_stale() == 1
        later.close()
        assert inflight_references(paths) == []
        p.hook = None
        r = post(c, records(1), key="stale-key")
        assert r.status_code == 409 and r.json()["error"] == "idempotency_key_expired"
    store.close()


# ------------------------------------------------------------------------------------ S02-S6

MARK = "ZQXMARK"


class Texty(Counting):
    """Accepts free text and lists next to x/y (like an SMS or a history) and any numeric field."""

    def validate(self, recs: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        for i, r in enumerate(recs):
            if any(k.startswith(MARK) for k in r):
                raise InvalidInput([{"index": i, "field": "*", "error": f"bad record {r!r}"}])
        return super().validate([{"x": r["x"], "y": r["y"]} for r in recs])

    def predict(self, recs: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        if any(r.get("note") == "explode" for r in recs):
            raise ValueError(f"cannot score {recs!r}")
        return super().predict(recs)


def _all_db_text(root: Path) -> str:
    out = []
    with db(root) as conn:
        tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")]
        for table in tables:
            for r in conn.execute(f"SELECT * FROM {table}"):
                for v in tuple(r):
                    out.append(bytes(v).decode("utf-8", "replace") if isinstance(v, bytes) else str(v))
    return "\n".join(out)


def test_events_carry_no_raw_inputs_or_secrets(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    p = Texty()
    declared = ("x", "y", "Air temperature [K]", "flag", "note", "tags", *(f"f{i:02d}" for i in range(40)))
    store = open_store(tmp_path, p, fields=declared)
    secret_headers = {"Authorization": f"Bearer {MARK}-token", "Cookie": f"session={MARK}-cookie"}
    ok_recs = [
        {
            "x": 1.23456789,
            "y": 2,
            "note": f"{MARK} sms text: call +81-90-0000-0000, password hunter2",
            "tags": [f"{MARK}-tag", "b"],
            "Air temperature [K]": 298.123456789,
            "flag": True,
            "profile": {"name": f"{MARK}-name"},
            "missing": None,
        },
        {"x": -1, "y": 0.5, "note": "", "tags": []},
    ]
    wide = [{"x": 0, "y": 0, **{f"f{i:02d}": float(i) for i in range(40)}}]
    with client(create_app(p, warm_up=False, recorder=store)) as c:
        r = post(c, ok_recs, key="secret-ok", **secret_headers)
        assert r.status_code == 200
        assert post(c, wide, key="wide").status_code == 200
        # a rejected record (its text is echoed by the predictor) and a failing predictor
        r = post(c, [{"x": 1, "y": 1, f"{MARK}_field": f"{MARK}-rejected"}], key="secret-rejected")
        assert r.status_code == 422
        r = post(c, [{"x": 1, "y": 1, "note": "explode", "tags": [f"{MARK}-boom"]}], key="secret-error")
        assert r.status_code == 500 and MARK not in r.text
    store.close()

    result = export_events(FactoryPaths(tmp_path))
    assert result.exported == 2 + 1 + 1 + 1
    exported_text = "".join(
        f.read_text(encoding="utf-8") for f in events_dir(FactoryPaths(tmp_path)).iterdir()
    )
    assert MARK not in exported_text and "hunter2" not in exported_text and "+81-90" not in exported_text
    db_text = _all_db_text(tmp_path)
    assert MARK not in db_text and "hunter2" not in db_text
    assert MARK not in caplog.text and "hunter2" not in caplog.text

    events = {e.prediction_id: e for e in read_events(FactoryPaths(tmp_path))}
    ok = sorted(
        (e for e in events.values() if e.idempotency_key == "secret-ok"), key=lambda e: e.prediction_id
    )
    assert [e.status for e in ok] == ["ok", "ok"]
    # input_ref: a digest reference to the record (the payload itself is not kept), no values
    for i, e in enumerate(ok):
        keyed = RecordDigester.for_paths(FactoryPaths(tmp_path)).record_digest(ok_recs[i])
        assert e.input_ref.digest == keyed != digest_json(ok_recs[i])
        assert e.input_ref.uri.startswith("urn:mlops-factory:online-input:") and MARK not in e.input_ref.uri
    # feature_summary: declared fields with finite numbers only (6 significant digits); a declared
    # text, list or boolean field contributes nothing, undeclared fields ("profile") never appear
    assert ok[0].feature_summary == {"air_temperature_k": 298.123, "x": 1.23457, "y": 2}
    assert ok[1].feature_summary == {"x": -1, "y": 0.5}
    [w] = [e for e in events.values() if e.idempotency_key == "wide"]
    assert len(w.feature_summary) == MAX_SUMMARY_FIELDS
    for e in events.values():
        assert all(IDENT.match(k) for k in e.feature_summary)
        assert all(type(v) in (int, float) for v in e.feature_summary.values())
    # failures carry neither outputs nor a summary, only the public error code
    [rej] = [e for e in events.values() if e.idempotency_key == "secret-rejected"]
    [err] = [e for e in events.values() if e.idempotency_key == "secret-error"]
    assert (rej.status, rej.output, rej.feature_summary) == ("rejected", {"error": "invalid_input"}, {})
    assert (err.status, err.output, err.feature_summary) == ("error", {"error": "inference_failed"}, {})

    # the rule is the same for every case: a pure function of the record and the declared fields
    rec = {"Text": "x" * 500, "image": [[0] * 3] * 4, "id": "C123", "n": float("nan"), "m": 2**60}
    assert feature_summary(rec, ["Text", "image", "id", "n", "m"]) == {"m": 1.15292e18}


# ------------------------------------------------------------------------------------ S02-S7


def _project(root: Path) -> None:
    (root / "pyproject.toml").write_text('[project]\nname = "t"\n\n[tool.mlops-factory]\nroot = true\n')


def _exported_ids(paths: FactoryPaths) -> list[str]:
    return [e.prediction_id for e in read_events(paths)]


def _db_ids(root: Path) -> list[str]:
    with db(root) as conn:
        return [r[0] for r in conn.execute("SELECT prediction_id FROM prediction_events ORDER BY seq")]


def test_event_export_is_idempotent(tmp_path: Path) -> None:
    _project(tmp_path)
    paths = FactoryPaths(tmp_path)
    p = Counting()
    store = open_store(tmp_path, p)
    with client(create_app(p, warm_up=False, recorder=store)) as c:

        def burst(tag: str, sizes: Sequence[int]) -> None:
            for i, n in enumerate(sizes):
                assert post(c, records(n, base=float(i)), key=f"{tag}-{i}").status_code == 200
                assert post(c, records(n, base=float(i)), key=f"{tag}-{i}").status_code == 200  # replay

        burst("a", [2, 1, 3])
        assert post(c, [{"x": "text", "y": 1}], key="a-bad").status_code == 422  # a rejected event

        first = export_events(paths)
        assert (first.exported, first.adopted, len(first.files)) == (7, 0, 1)
        assert export_events(paths).exported == 0  # nothing new: nothing written
        assert len(list(events_dir(paths).iterdir())) == 1
        assert _exported_ids(paths) == _db_ids(tmp_path)

        burst("b", [2])
        assert export_events(paths).exported == 2
        assert _exported_ids(paths) == _db_ids(tmp_path)

        # a crash after the file is complete and before the high-water mark is advanced
        burst("c", [3])
        env = {k: v for k, v in os.environ.items() if not k.startswith("FACTORY_CRASH")}
        env |= {"FACTORY_PROJECT_ROOT": str(tmp_path), "FACTORY_CRASH_AT": "prediction_export_after_file"}
        crashed = subprocess.run(
            [sys.executable, "-m", "mlops_factory.serving.events"], env=env, capture_output=True, timeout=120
        )
        assert crashed.returncode == 137, crashed.stderr
        with db(tmp_path) as conn:
            assert conn.execute("SELECT last_seq FROM prediction_exports").fetchone()[0] == 9
        assert len(_exported_ids(paths)) == 12  # the file is there, the mark is not
        resumed = export_events(paths)
        assert (resumed.exported, resumed.adopted, resumed.high_water) == (0, 3, 12)
        assert _exported_ids(paths) == _db_ids(tmp_path)

        # a file at the high-water mark that does not hold the expected events is refused
        burst("d", [2])
        env["FACTORY_CRASH_AT"] = "prediction_export_after_file"
        assert (
            subprocess.run(
                [sys.executable, "-m", "mlops_factory.serving.events"],
                env=env,
                capture_output=True,
                timeout=120,
            ).returncode
            == 137
        )
        [partial] = [f for f in events_dir(paths).iterdir() if f.name.startswith(f"{12:012d}-")]
        lines = partial.read_text().splitlines()
        partial.write_text(lines[0] + "\n")
        with pytest.raises(ExportError):
            export_events(paths)
        partial.write_text("\n".join(lines) + "\n")
        assert export_events(paths).adopted == 2

        # concurrent exporters never write an event twice
        burst("e", [1, 2, 1])
        with_threads: list[int] = []
        ts = [
            threading.Thread(target=lambda: with_threads.append(export_events(paths).exported))
            for _ in range(4)
        ]
        for t in ts:
            t.start()
        for t in ts:
            t.join(60)
        assert sorted(with_threads) == [0, 0, 0, 4]
    store.close()
    ids = _exported_ids(paths)
    assert ids == _db_ids(tmp_path) and len(ids) == len(set(ids)) == 18
    # the CLI export reports in JSON and is a no-op now
    env.pop("FACTORY_CRASH_AT")
    out = subprocess.run(
        [sys.executable, "-m", "mlops_factory.serving.events"],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert out.returncode == 0 and json.loads(out.stdout)["exported"] == 0


# ------------------------------------------------------------------------------------ worker wiring


def test_worker_main_serves_only_with_prediction_records(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The production entry point records into the project's control ledger, with the single
    release derived from the candidate, and refuses to start without a record store."""
    _project(tmp_path)
    monkeypatch.setenv("FACTORY_PROJECT_ROOT", str(tmp_path))
    p = Counting(C1)
    manifest = SimpleNamespace(case="anomaly_demo", run=SimpleNamespace(mlflow_model_version=1))
    loaded = LoadedCandidate(C1, BUNDLE, tmp_path, manifest, p, False)  # type: ignore[arg-type]
    monkeypatch.setattr(worker_mod, "load_predictor", lambda paths, digest, warmup: loaded)
    served: list[dict[str, Any]] = []

    def fake_serve(predictor: Any, host: str, port: int, **kw: Any) -> int:
        store = kw["recorder"]
        assert isinstance(store, PredictionStore) and predictor is p and host == "127.0.0.1"
        with client(create_app(predictor, warm_up=False, recorder=store)) as c:
            status = post(c, records(1), key="main-key").status_code
        served.append({"status": status, "release": store.release})
        return 0

    monkeypatch.setattr(worker_mod, "serve", fake_serve)
    port = _free_port()
    assert worker_mod.main(["--candidate", C1, "--port", str(port)]) == 0
    [s] = served
    assert s["status"] == 200
    release = s["release"]
    assert release.release_id == "rel-" + C1.removeprefix("sha256:") and release.route_generation == 0
    assert release.bundle == BUNDLE and release.model.artifact_digest == BUNDLE
    stored = row(tmp_path, "main-key")
    assert stored is not None and stored["state"] == "ok" and stored["candidate"] == C1

    # a record timeout that is not below the request timeout is an invalid option
    args = ["--candidate", C1, "--port", str(port), "--timeout-s", "1", "--record-timeout-s", "1"]
    assert worker_mod.main(args) == worker_mod.EXIT_USAGE
    # no usable control ledger: the worker does not start (no prediction without a record)
    other = tmp_path / "other"
    (other / ".factory" / "control.sqlite").mkdir(parents=True)
    _project(other)
    monkeypatch.setenv("FACTORY_PROJECT_ROOT", str(other))
    assert worker_mod.main(["--candidate", C1, "--port", str(port)]) == worker_mod.EXIT_RECORDS
    assert len(served) == 1


# ------------------------------------------------------------------------------ review fixes (2026-11-15)


def test_store_refuses_a_model_that_is_not_its_release(tmp_path: Path) -> None:
    """Review fix 1: predictions are never attributed to a release that did not make them."""
    p1, p2 = Counting(C1), Counting(C2)
    store = open_store(tmp_path, p1)
    with pytest.raises(ReleaseMismatch):  # a store bound to C1 cannot serve C2's predictor
        create_app(p2, warm_up=False, recorder=store)
    other_version = Counting(C1)
    other_version._info = replace(p1.info, model_version=2)
    with pytest.raises(ReleaseMismatch):
        create_app(other_version, warm_up=False, recorder=store)

    # the model behind a running app is swapped: refused before anything is reserved or inferred
    app = create_app(p1, warm_up=False, recorder=store)
    with client(app) as c:
        assert post(c, records(1), key="before-swap").status_code == 200
        app.state.serving.predictor = p2
        r = post(c, records(1), key="after-swap")
        assert r.status_code == 503 and r.json()["error"] == "record_unavailable"
        assert "predictions" not in r.json() and p2.calls == 0
        assert row(tmp_path, "after-swap") is None
    # an outcome of another model is not recorded as a success of this release
    res = store.reserve("direct-key", "req-direct", records(1), wait_s=0, served=p1.info)
    body = b'{"candidate":"' + C2.encode() + b'","model_version":1,"predictions":[{}]}'
    outcome = InferenceOutcome("req-direct", C2, 1, res.input_digest, 1, [{"score": 0.5}], 1.0, res, body)
    with pytest.raises(RecordUnavailable):
        store.record(outcome)
    store.done(res)
    left = row(tmp_path, "direct-key")
    assert left is not None and left["state"] == "reserved" and events_of(tmp_path, "direct-key") == []
    with db(tmp_path) as conn:
        assert {r[0] for r in conn.execute("SELECT DISTINCT candidate FROM prediction_requests")} == {C1}
        assert C2 not in "".join(r[0] for r in conn.execute("SELECT event_json FROM prediction_events"))
    store.close()


def test_unrecordable_output_keeps_the_worker_unready(tmp_path: Path) -> None:
    """Review fix 2: an output the event contract cannot hold (key "Score") is found by the
    warm-up probe (never ready, on_fatal) and, without a warm-up, answered 500 per request."""

    class Upper(Counting):
        def predict(self, recs: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
            return [{"Score": o["score"]} for o in super().predict(recs)]

    fatal: list[str] = []
    p = Upper()
    store = open_store(tmp_path, p)
    app = create_app(p, warm_up=True, on_fatal=fatal.append, recorder=store)
    with client(app) as c:
        _wait_until(lambda: app.state.serving.status != "warming")
        ready = c.get("/readyz")
        assert ready.status_code == 503 and ready.json()["status"] == "failed"
        assert "warm-up output cannot be recorded" in ready.json()["detail"] and len(fatal) == 1
        assert post(c, records(1), key="never").json()["error"] == "not_ready"
        assert "predict" not in vars(p) and p.calls == 1  # the probe's wrapper is gone again
    assert row(tmp_path, "never") is None

    # declared warm (no warm-up): the output is refused per request, never 503, never recorded ok
    app = create_app(p, warm_up=False, recorder=store)
    with client(app) as c:
        for i in range(2):
            r = post(c, records(1), key=f"upper-{i}")
            assert r.status_code == 500 and r.json()["error"] == "invalid_prediction"
            assert "predictions" not in r.json()
            failed = row(tmp_path, f"upper-{i}")
            assert failed is not None and failed["state"] == "failed"
            assert failed["last_error"] == "invalid_prediction"
    # the same predictor with recordable outputs warms up, passes the probe and is served
    good = Counting(C1)
    app = create_app(good, warm_up=True, recorder=store)
    with client(app) as c:
        _wait_until(lambda: app.state.serving.status != "warming")
        assert c.get("/readyz").status_code == 200 and good.calls == 1 and "predict" not in vars(good)
        assert post(c, records(2), key="good-key").status_code == 200
    store.close()


def test_summary_uses_only_declared_fields_with_a_permissive_predictor(tmp_path: Path) -> None:
    """Review fix 3: a predictor that accepts any extra field cannot turn client-chosen keys or
    values into summary entries; only the input schema's numeric fields are summarised."""

    class Permissive(Counting):
        def validate(self, recs: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
            return super().validate([{"x": r["x"], "y": r["y"]} for r in recs])

    p = Permissive()
    store = open_store(tmp_path, p, fields=("x", "y"))
    rec = {"x": 1.5, "y": -2, f"{MARK}_pin_1234": 1234, "account_number": 9876543210, "note": MARK}
    with client(create_app(p, warm_up=False, recorder=store)) as c:
        assert post(c, [rec], key="permissive").status_code == 200
    store.close()
    [ev] = events_of(tmp_path, "permissive")
    assert ev["feature_summary"] == {"x": 1.5, "y": -2}
    assert (
        MARK not in json.dumps(ev) and "9876543210" not in json.dumps(ev) and "account" not in json.dumps(ev)
    )

    # the declared fields come from the verified bundle's input schema (both forms in use)
    from mlops_factory.cases.anomaly_demo.predictor import INPUT_SCHEMA as ANOMALY_INPUT
    from mlops_factory.lineage.toy import INPUT_SCHEMA as TOY_INPUT

    assert declared_numeric_fields(ANOMALY_INPUT) == tuple(
        sorted(f["name"] for f in ANOMALY_INPUT["fields"] if f["dtype"] == "float")
    )
    assert (
        "Type" not in declared_numeric_fields(ANOMALY_INPUT)
        and len(declared_numeric_fields(ANOMALY_INPUT)) == 5
    )
    assert declared_numeric_fields(TOY_INPUT) == tuple(sorted(c["name"] for c in TOY_INPUT["columns"]))
    bundle = tmp_path / "bundle"
    (bundle / "schema").mkdir(parents=True)
    (bundle / "schema" / "input.json").write_text(json.dumps(ANOMALY_INPUT))
    assert bundle_summary_fields(bundle) == declared_numeric_fields(ANOMALY_INPUT)
    (bundle / "schema" / "input.json").write_text("not json")
    assert bundle_summary_fields(bundle) == () and bundle_summary_fields(tmp_path / "missing") == ()
