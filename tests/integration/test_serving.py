"""S01: verified-bundle loader, FastAPI app and loopback Uvicorn worker.

Real worker processes on free 127.0.0.1 ports. ToyPredictor servers are started from a
test-only launcher script written into tmp_path that calls the public `serving.worker.serve`
(the production entry point has no test backdoor). Bundle tests freeze a toy candidate in a
temporary project (R02) and use the real loader path; a temporary LOADERS entry is injected
in-process only (monkeypatch), never through the environment or the CLI.
"""

from __future__ import annotations

import json
import os
import random
import re
import socket
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import httpx
import psutil
import pytest
from starlette.testclient import TestClient

from mlops_factory.canonical import digest_json
from mlops_factory.interfaces import predictor as predictor_mod
from mlops_factory.interfaces.predictor import PredictorLoadError, ToyPredictor
from mlops_factory.lineage.freeze import bundle_object_digest, freeze, load_candidate
from mlops_factory.lineage.toy import build_toy_project, flip_byte
from mlops_factory.objects import object_dir
from mlops_factory.serving import worker
from mlops_factory.serving.app import create_app
from mlops_factory.serving.loader import load_predictor

CANDIDATE = "sha256:" + "ab" * 32
START_TIMEOUT_S = 60.0
PREDICT = "/v1/predict"
OK = {"records": [{"x": 1, "y": 2}]}

LAUNCHER = '''
"""Test-only launcher: one ToyPredictor served through mlops_factory.serving.worker.serve."""
import argparse
import sys
import time

from mlops_factory.interfaces.predictor import InvalidInput, ToyPredictor
from mlops_factory.serving.worker import ServingError, serve

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, required=True)
ap.add_argument("--candidate", required=True)
ap.add_argument("--delay", type=float, default=0.0)
ap.add_argument("--warm-delay", type=float, default=0.0)
ap.add_argument("--warm-fail", action="store_true")
ap.add_argument("--timeout", type=float, default=10.0)
ap.add_argument("--max-concurrency", type=int, default=2)
ap.add_argument("--max-body", type=int, default=1 << 20)
ap.add_argument("--echo", action="store_true")
a = ap.parse_args()


class Toy(ToyPredictor):
    def warmup(self):
        time.sleep(a.warm_delay)
        if a.warm_fail:
            raise RuntimeError("simulated warm-up failure")
        delay, self.delay_s = self.delay_s, 0.0
        try:
            super().warmup()
        finally:
            self.delay_s = delay


class Echo(Toy):
    """An untrusted predictor: its error texts quote request values (plus a lone surrogate)."""

    def validate(self, records):
        for i, r in enumerate(records):
            for k, v in r.items():
                if isinstance(v, str):
                    raise InvalidInput([{"index": i, "field": k, "error": "bad value " + v + chr(0xDFFF)}])
        return super().validate(records)

    def predict(self, records):
        if records and records[0].get("x") == 42:
            raise ValueError("cannot score " + repr(records[0]))
        return super().predict(records)


try:
    code = serve(
        (Echo if a.echo else Toy)(a.candidate, delay_s=a.delay),
        "127.0.0.1",
        a.port,
        timeout_s=a.timeout,
        max_concurrency=a.max_concurrency,
        max_body_bytes=a.max_body,
    )
except ServingError as exc:
    print(f"serving: {exc}", file=sys.stderr, flush=True)
    code = exc.exit_code
sys.exit(code)
'''


# ------------------------------------------------------------------------------------ helpers


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _accepting(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(1.0)
        return s.connect_ex(("127.0.0.1", port)) == 0


def _worker_cmd(*args: str) -> list[str]:
    """The production entry point (it has no test options)."""
    return [sys.executable, "-m", "mlops_factory.serving.worker", *args]


def _client(port: int, timeout: float = 30.0) -> httpx.Client:
    return httpx.Client(base_url=f"http://127.0.0.1:{port}", trust_env=False, timeout=timeout)


def _stop(proc: subprocess.Popen[bytes]) -> int:
    if proc.poll() is None:
        proc.terminate()
        try:
            return proc.wait(15)
        except subprocess.TimeoutExpired:
            proc.kill()
            return proc.wait(10)
    return int(proc.returncode)


@dataclass
class Server:
    proc: subprocess.Popen[bytes]
    port: int
    log_path: Path

    def client(self, timeout: float = 30.0) -> httpx.Client:
        return _client(self.port, timeout)

    def log(self) -> str:
        return self.log_path.read_text(errors="replace")

    def wait(self, what: str = "live", timeout: float = START_TIMEOUT_S) -> None:
        path = "/livez" if what == "live" else "/readyz"
        deadline = time.monotonic() + timeout
        with self.client(timeout=2.0) as c:
            while time.monotonic() < deadline:
                if self.proc.poll() is not None:
                    raise AssertionError(f"server exited with {self.proc.returncode}:\n{self.log()}")
                try:
                    if c.get(path).status_code == 200:
                        return
                except httpx.TransportError:
                    pass
                time.sleep(0.05)
        raise AssertionError(f"server not {what} after {timeout:.0f}s:\n{self.log()}")


@pytest.fixture
def toy_server(tmp_path: Path) -> Iterator[Callable[..., Server]]:
    """start(port=None, wait="live"|"ready"|None, **launcher options) -> Server; all stopped at the end."""
    script = tmp_path / "toy_launcher.py"
    script.write_text(LAUNCHER, encoding="utf-8")
    started: list[subprocess.Popen[bytes]] = []

    def start(port: int | None = None, *, wait: str | None = "live", **opts: Any) -> Server:
        port = port or free_port()
        cmd = [sys.executable, str(script), "--port", str(port), "--candidate", CANDIDATE]
        for key, value in opts.items():
            flag = "--" + key.replace("_", "-")
            cmd += [flag] if value is True else [flag, str(value)]
        log_path = tmp_path / f"server-{port}-{uuid.uuid4().hex[:6]}.log"
        with log_path.open("wb") as fh:
            proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=tmp_path)
        started.append(proc)
        srv = Server(proc, port, log_path)
        if wait:
            srv.wait(wait)
        return srv

    yield start
    for proc in started:
        _stop(proc)


def _records(n: int, seed: int = 20261115) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    out: list[dict[str, Any]] = [{"x": rng.uniform(-1e3, 1e3), "y": rng.uniform(-1e3, 1e3)} for _ in range(n)]
    # floats that only survive an exact round trip, ints that are normalized, sign edge cases
    out += [
        {"x": 0.1, "y": 0.2},
        {"x": 1, "y": -1},
        {"x": -0.0, "y": 5e-324},
        {"x": 1e300, "y": 1e300},
        {"x": -7, "y": 3},
    ]
    return out


def _wait_until(cond: Callable[[], bool], timeout: float = 15.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if cond():
            return
        time.sleep(0.05)
    raise AssertionError("condition not reached in time")


def _in_flight(c: httpx.Client) -> int:
    return int(c.get("/readyz").json()["in_flight"])


# ------------------------------------------------------------------------------------ S01-S1


def test_http_prediction_matches_local_predict(toy_server: Callable[..., Server]) -> None:
    srv = toy_server(wait="ready")
    local = ToyPredictor(CANDIDATE)
    with srv.client() as c:
        ready = c.get("/readyz").json()
        assert ready["status"] == "ready" and ready["candidate"] == CANDIDATE
        assert ready["model_version"] == 1 and ready["max_batch"] == 64

        records = _records(40)
        r = c.post(PREDICT, json={"records": records}, headers={"X-Request-ID": "req-s01-1"})
        assert r.status_code == 200, r.text
        assert r.headers["content-type"] == "application/json"
        assert r.headers["x-request-id"] == "req-s01-1"
        body = r.json()
        assert set(body) == {"candidate", "model_version", "predictions"}
        assert body["candidate"] == CANDIDATE and body["model_version"] == 1
        expected = local.predict(records)
        assert body["predictions"] == expected
        assert json.dumps(body["predictions"]) == json.dumps(expected)  # exact floats, same order
        assert all(type(p["score"]) is float and type(p["positive"]) is bool for p in body["predictions"])

        # a single record and a full batch; repeated requests give identical answers
        one = c.post(PREDICT, json={"records": [records[41]]}).json()
        assert one["predictions"] == [expected[41]] == [{"score": 0.0, "positive": False}]
        full = [{"x": float(i), "y": -2.0 * i + 0.25} for i in range(64)]
        first, again = (c.post(PREDICT, json={"records": full}) for _ in range(2))
        assert first.status_code == again.status_code == 200
        assert first.json() == again.json()
        assert first.json()["predictions"] == local.predict(full)


# ------------------------------------------------------------------------------------ S01-S2


def test_readyz_only_after_warmup(toy_server: Callable[..., Server]) -> None:
    srv = toy_server(warm_delay=2.5)  # live: the process answers, warm-up still running
    with srv.client() as c:
        r = c.get("/readyz")
        assert r.status_code == 503 and r.json() == {"status": "warming"}
        p = c.post(PREDICT, json=OK)
        assert p.status_code == 503 and p.json()["error"] == "not_ready"
        assert "predictions" not in p.json() and p.headers["retry-after"] == "1"

        seen: list[int] = []
        deadline = time.monotonic() + START_TIMEOUT_S
        while time.monotonic() < deadline:
            assert c.get("/livez").status_code == 200  # alive throughout the warm-up
            r = c.get("/readyz")
            seen.append(r.status_code)
            if r.status_code == 200:
                break
            time.sleep(0.05)
        assert seen[-1] == 200 and set(seen[:-1]) == {503} and len(seen) > 1
        ready = r.json()
        assert ready["status"] == "ready" and ready["candidate"] == CANDIDATE
        assert type(ready["model_version"]) is int and ready["model_version"] == 1
        assert ready["warmup_s"] >= 2.5

        p = c.post(PREDICT, json=OK)
        assert p.status_code == 200 and p.json()["predictions"] == [{"score": 3.0, "positive": True}]
        assert c.get("/readyz").status_code == 200

    # a warm-up that fails never becomes ready, and the worker stops with a nonzero exit
    bad = toy_server(warm_delay=3.0, warm_fail=True)
    statuses: list[int] = []
    with bad.client(timeout=5.0) as c:
        while bad.proc.poll() is None:
            try:
                statuses.append(c.get("/readyz").status_code)
            except httpx.TransportError:
                break
            time.sleep(0.05)
    assert bad.proc.wait(30) == worker.EXIT_WARMUP
    assert statuses and set(statuses) == {503}
    log = bad.log()
    assert "warm-up failed (RuntimeError)" in log and "is not served" in log
    assert not _accepting(bad.port)


# ------------------------------------------------------------------------------------ S01-S3


def test_invalid_requests_are_rejected(toy_server: Callable[..., Server]) -> None:
    limit = 4096
    srv = toy_server(max_body=limit, wait="ready")
    marker = "S01-RAW-VALUE-" + uuid.uuid4().hex
    ok_bytes = json.dumps(OK).encode()

    def post(c: httpx.Client, content: Any, ctype: str = "application/json") -> httpx.Response:
        return c.post(PREDICT, content=content, headers={"content-type": ctype})

    def rejected(r: httpx.Response, status: int, code: str) -> dict[str, Any]:
        assert r.status_code == status, r.text
        body = r.json()
        assert body["error"] == code and "predictions" not in body, body
        return dict(body)

    with srv.client() as c:
        # NaN/Infinity, overflowing numbers and other non-JSON: 400 before any schema check
        for raw in (
            b'{"records": [{"x": NaN, "y": 1}]}',
            b'{"records": [{"x": Infinity, "y": 1}]}',
            b'{"records": [{"x": 1, "y": -Infinity}]}',
            b'{"records": [{"x": 1e999, "y": 1}]}',
            b'{"records": [{"x": ' + b"9" * 30 + b', "y": 1}]}',
            b'{"records": [{"x": 1, "x": 2, "y": 1}]}',
            b'{"records": [{"x": 1, "y": 1}]',
            b"\xff\xfe{}",
            b"",
        ):
            rejected(post(c, raw), 400, "invalid_json")
        assert "NaN" in rejected(post(c, b'{"records": [{"x": NaN, "y": 1}]}'), 400, "invalid_json")["detail"]

        rejected(post(c, ok_bytes, "text/plain"), 415, "unsupported_media_type")

        # oversized: by Content-Length before reading, and while streaming a chunked body
        padded = ok_bytes + b" " * (limit + 1 - len(ok_bytes))  # valid JSON, one byte over
        rejected(post(c, padded), 413, "payload_too_large")

        def chunks() -> Iterator[bytes]:
            yield ok_bytes
            for _ in range(6):
                yield b" " * 1000

        rejected(post(c, chunks()), 413, "payload_too_large")
        exact = ok_bytes + b" " * (limit - len(ok_bytes))
        assert post(c, exact).status_code == 200  # the limit itself is accepted

        # more records than info.max_batch (64), in a small body
        many = json.dumps({"records": [{"x": 1, "y": 1}] * 65}).encode()
        assert len(many) < limit
        rejected(post(c, many), 413, "too_many_records")
        assert post(c, json.dumps({"records": [{"x": 1, "y": 1}] * 64}).encode()).status_code == 200

        # wrong shape or schema: 422 with the field and the record index
        for doc, index, field in (
            ([1, 2], -1, "*"),
            ({}, -1, "records"),
            ({"rows": [OK["records"]]}, -1, "rows"),
            ({"records": {"x": 1, "y": 2}}, -1, "records"),
            ({"records": []}, -1, "records"),
            ({"records": OK["records"], "note": marker}, -1, "note"),
            ({"records": [[1, 2]]}, 0, "*"),
            ({"records": [{"x": 1}]}, 0, "y"),
            ({"records": [{"x": 1, "y": 2, "z": 3}]}, 0, "z"),
            ({"records": [{"x": marker, "y": 2}]}, 0, "x"),
            ({"records": [{"x": True, "y": 2}]}, 0, "x"),
            ({"records": [{"x": None, "y": 2}]}, 0, "x"),
        ):
            r = c.post(PREDICT, json=doc)
            errors = rejected(r, 422, "invalid_input")["errors"]
            assert {"index": index, "field": field} == {k: errors[0][k] for k in ("index", "field")}, doc
            assert all(set(e) == {"index", "field", "error"} for e in errors)
            assert marker not in json.dumps(errors)  # values are never echoed

        mixed = [OK["records"][0], {"x": "a", "y": 1}, OK["records"][0], {"y": 1}]
        errors = rejected(c.post(PREDICT, json={"records": mixed}), 422, "invalid_input")["errors"]
        assert [(e["index"], e["field"]) for e in errors] == [(1, "x"), (3, "x")]

        assert c.get(PREDICT).status_code == 405
        # after all rejections the worker still answers correctly
        r = c.post(PREDICT, json=OK)
        assert r.status_code == 200 and r.json()["predictions"] == [{"score": 3.0, "positive": True}]

    assert _stop(srv.proc) == 0
    log = srv.log()
    assert '"POST /v1/predict HTTP/1.1" 422' in log and '"POST /v1/predict HTTP/1.1" 413' in log
    assert marker not in log  # request bodies never reach the logs


# ------------------------------------------------------------------------------------ S01-S4


class _BundleToy(ToyPredictor):
    """ToyPredictor bound to a frozen toy candidate; reads its config from the verified bundle."""

    def __init__(self, bundle_dir: Path, manifest: Any) -> None:
        super().__init__(candidate=manifest.content_digest())
        self._info = replace(
            self._info,
            model_id=manifest.model_id,
            model_version=manifest.run.mlflow_model_version,
            input_schema=manifest.input_schema,
            output_schema=manifest.output_schema,
        )
        cfg = json.loads((bundle_dir / "artifacts" / "config" / "threshold.json").read_text())
        self.threshold = cfg["threshold"]


@pytest.fixture(autouse=True)
def _loaders_keep_their_order() -> Iterator[None]:
    """Restore the exact LOADERS table after each test. monkeypatch's undo of `delitem` re-inserts
    the key at the end, which changes the table's order, and the evaluator's runtime integrity check
    (G04) then refuses every later acceptance in the same worker (review of S07). An autouse fixture
    is set up before `monkeypatch`, so this teardown runs after monkeypatch's undo."""
    saved = dict(predictor_mod.LOADERS)
    yield
    predictor_mod.LOADERS.clear()
    predictor_mod.LOADERS.update(saved)


def _use_loader(monkeypatch: pytest.MonkeyPatch, build: Callable[[Path, Any], Any]) -> list[tuple[Path, str]]:
    calls: list[tuple[Path, str]] = []

    def loader(bundle_dir: Path, manifest: Any) -> Any:
        calls.append((bundle_dir, manifest.content_digest()))
        return build(bundle_dir, manifest)

    monkeypatch.setattr(predictor_mod, "s01_test_loader", loader, raising=False)
    monkeypatch.setitem(predictor_mod.LOADERS, "anomaly_demo", f"{predictor_mod.__name__}:s01_test_loader")
    return calls


def test_tampered_or_unloadable_bundle_refuses_to_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    toy = build_toy_project(tmp_path, model="npz")
    digest = freeze(toy.paths, toy.inputs, toy.tracking).digest
    man = load_candidate(toy.paths, digest)
    bundle = object_dir(toy.paths.objects, bundle_object_digest(man))

    # control: the intact bundle loads through LOADERS with the verified bundle dir, and warms up
    calls = _use_loader(monkeypatch, _BundleToy)
    loaded = load_predictor(toy.paths, digest)
    assert calls == [(bundle, digest)] and loaded.bundle_dir == bundle
    assert loaded.warmed and loaded.predictor.warmed
    assert loaded.predictor.info.candidate == digest
    assert loaded.predictor.info.model_version == man.run.mlflow_model_version == 2
    assert loaded.predictor.threshold == 0.6125

    def refused(match: str, candidate: str = digest) -> None:
        calls.clear()
        with pytest.raises(PredictorLoadError, match=match):
            load_predictor(toy.paths, candidate)
        assert calls == []  # refused before any loader ran

    # a flipped byte in the model: refused, and the production worker exits without listening
    flip = flip_byte(bundle / "artifacts" / "model" / "model.npz")
    try:
        refused("artifacts/model/model.npz digest mismatch")
        port = free_port()
        out = subprocess.run(
            _worker_cmd("--candidate", digest, "--port", str(port)),
            env={**os.environ, "FACTORY_PROJECT_ROOT": str(toy.root)},
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert out.returncode == worker.EXIT_LOAD, out.stderr
        assert "refused to start" in out.stderr and "artifacts/model/model.npz digest mismatch" in out.stderr
        assert "serving candidate" not in out.stdout + out.stderr
        assert not _accepting(port)
    finally:
        flip.restore()

    # a missing artifact, a planted pickle, a tampered candidate document
    scaler = bundle / "artifacts" / "transform" / "scaler.npz"
    moved = tmp_path / "scaler.npz.moved"
    os.rename(scaler, moved)
    try:
        refused("artifacts/transform/scaler.npz digest mismatch")
    finally:
        os.rename(moved, scaler)
    planted = bundle / "artifacts" / "model" / "extra.pkl"
    planted.write_bytes(b"\x80\x04\x95\x05\x00\x00\x00\x00\x00\x00\x00K\x01.")
    try:
        refused("unexpected files")
    finally:
        planted.unlink()
    doc = toy.paths.lineage / "docs" / "candidate-v1" / f"{digest.removeprefix('sha256:')}.json"
    flip = flip_byte(doc)
    try:
        refused("does not match its digest")
    finally:
        flip.restore()
    refused("not in the lineage store", "sha256:" + "f" * 64)
    refused("not a candidate digest", "champion")  # aliases are never resolved
    calls.clear()
    assert load_predictor(toy.paths, digest).candidate == digest and len(calls) == 1  # restored

    # unloadable: every failure on the loader path makes the worker exit nonzero without listening
    monkeypatch.setenv("FACTORY_PROJECT_ROOT", str(toy.root))

    def start_refused(pattern: str, candidate: str = digest) -> None:
        port = free_port()
        capsys.readouterr()
        assert worker.main(["--candidate", candidate, "--port", str(port)]) == worker.EXIT_LOAD
        err = capsys.readouterr().err
        assert "refused to start" in err and re.search(pattern, err), err
        assert not _accepting(port)

    def raising(bundle_dir: Path, manifest: Any) -> Any:
        raise ValueError("model.npz: array 'center' has the wrong shape")

    def schema_mismatch(bundle_dir: Path, manifest: Any) -> Any:
        p = _BundleToy(bundle_dir, manifest)
        p._info = replace(p._info, input_schema="sha256:" + "1" * 64)
        return p

    def other_candidate(bundle_dir: Path, manifest: Any) -> Any:
        p = _BundleToy(bundle_dir, manifest)
        p._info = replace(p._info, candidate="sha256:" + "2" * 64, model_version=7)
        return p

    _use_loader(monkeypatch, raising)
    start_refused(r"loader for case 'anomaly_demo' failed .*ValueError: model\.npz")
    _use_loader(monkeypatch, lambda b, m: object())
    start_refused("does not implement Predictor")
    _use_loader(monkeypatch, schema_mismatch)
    start_refused(r"signature mismatch\): input_schema")
    _use_loader(monkeypatch, other_candidate)
    start_refused(r"signature mismatch\): candidate: .*model_version: predictor reports 7")
    monkeypatch.setitem(predictor_mod.LOADERS, "anomaly_demo", "mlops_factory.serving.no_such_loader:load")
    start_refused("cannot be imported")
    monkeypatch.delitem(predictor_mod.LOADERS, "anomaly_demo")
    start_refused("no predictor loader registered for case 'anomaly_demo'")

    # a candidate frozen without a numeric registry version is not served
    unregistered = freeze(
        toy.paths, replace(toy.inputs, model_name=None, model_version=None), toy.tracking
    ).digest
    calls = _use_loader(monkeypatch, _BundleToy)
    start_refused("no numeric registry model version", unregistered)
    assert len(calls) == 1

    # a warm-up failure refuses too (the online worker's background warm-up: see S01-S2)
    class ColdToy(_BundleToy):
        def warmup(self) -> None:
            raise RuntimeError("cannot run the warm-up example")

    _use_loader(monkeypatch, ColdToy)
    with pytest.raises(PredictorLoadError, match=r"warm-up failed \(RuntimeError\)"):
        load_predictor(toy.paths, digest)


# ------------------------------------------------------------------------------------ S01-S5


def test_timeout_and_bounded_concurrency(toy_server: Callable[..., Server]) -> None:
    slow = toy_server(delay=3.0, timeout=0.5, max_concurrency=1, wait=None)
    wide = toy_server(delay=2.0, timeout=30, max_concurrency=2, wait=None)
    slow.wait("ready")
    wide.wait("ready")

    with slow.client() as c:
        t0 = time.monotonic()
        r = c.post(PREDICT, json=OK)
        took = time.monotonic() - t0
        assert r.status_code == 504 and r.json()["error"] == "timeout" and "predictions" not in r.json()
        assert 0.5 <= took < 2.5  # answered at the timeout, not after the 3 s inference
        # the timed-out computation still holds the only slot: refused at once, not queued
        r = c.post(PREDICT, json=OK)
        assert r.status_code == 503 and r.json()["error"] == "overloaded" and r.headers["retry-after"] == "1"
        assert _in_flight(c) == 1
        assert time.monotonic() - t0 < 3.0  # all of this happened while the computation ran
        _wait_until(lambda: _in_flight(c) == 0)
        assert c.post(PREDICT, json=OK).status_code == 504  # the slot was released (504, not 503)

    barrier = threading.Barrier(4)

    def call(i: int) -> tuple[int, httpx.Response, float]:
        with wide.client() as cc:
            barrier.wait()
            r = cc.post(PREDICT, json={"records": [{"x": float(i), "y": 0.5}]})
            return i, r, time.monotonic()

    with ThreadPoolExecutor(4) as ex:
        results = list(ex.map(call, range(4)))
    assert sorted(r.status_code for _, r, _ in results) == [200, 200, 503, 503]
    done_ok = [t for _, r, t in results if r.status_code == 200]
    done_busy = [t for _, r, t in results if r.status_code == 503]
    assert max(done_busy) < min(done_ok)  # refused while both admitted inferences were running
    for i, r, _ in results:
        if r.status_code == 200:
            assert r.json()["predictions"] == [{"score": i + 0.5, "positive": True}]
        else:
            assert r.json()["error"] == "overloaded" and "predictions" not in r.json()
    with wide.client() as c:
        _wait_until(lambda: _in_flight(c) == 0)
        assert c.post(PREDICT, json=OK).status_code == 200


def test_event_loop_stays_responsive(toy_server: Callable[..., Server]) -> None:
    srv = toy_server(delay=3.0, timeout=30, max_concurrency=2, wait="ready")
    results: dict[int, tuple[httpx.Response, float]] = {}

    def call(i: int) -> None:
        with srv.client() as cc:
            r = cc.post(PREDICT, json={"records": [{"x": float(i), "y": -0.25}]})
            results[i] = (r, time.monotonic())

    threads = [threading.Thread(target=call, args=(i,)) for i in range(2)]
    for t in threads:
        t.start()
    latencies: list[float] = []
    with srv.client(timeout=5.0) as c:
        _wait_until(lambda: _in_flight(c) == 2, timeout=10.0)
        for _ in range(10):
            t0 = time.monotonic()
            assert c.get("/livez").status_code == 200
            latencies.append(time.monotonic() - t0)
            r = c.get("/readyz")
            assert r.status_code == 200 and r.json()["in_flight"] == 2
        third = c.post(PREDICT, json=OK)
        assert third.status_code == 503 and third.json()["error"] == "overloaded"
        probes_done = time.monotonic()
    for t in threads:
        t.join(60)
    assert sorted(results) == [0, 1]
    assert probes_done < min(t for _, t in results.values())  # all probes answered mid-inference
    assert max(latencies) < 1.0
    for i, (r, _) in results.items():
        assert r.status_code == 200
        assert r.json()["predictions"] == ToyPredictor().predict([{"x": float(i), "y": -0.25}])


# ------------------------------------------------------------------------------------ S01-S6


def _foreign_listener(port: int) -> subprocess.Popen[bytes]:
    code = (
        "import socket\n"
        "s=socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)\n"
        f"s.bind(('127.0.0.1',{port})); s.listen(8); print('ready', flush=True)\n"
        "while True:\n"
        "    c,_=s.accept(); c.sendall(b'other-process\\n'); c.close()\n"
    )
    proc = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE)
    assert proc.stdout is not None and proc.stdout.readline().strip() == b"ready"
    return proc


def _banner(port: int) -> bytes:
    with socket.create_connection(("127.0.0.1", port), timeout=10) as s:
        return s.recv(64)


def test_binds_loopback_and_refuses_busy_port(toy_server: Callable[..., Server], tmp_path: Path) -> None:
    srv = toy_server(wait="ready")
    proc = psutil.Process(srv.proc.pid)
    listen = sorted(
        {
            (c.laddr.ip, c.laddr.port)
            for c in proc.net_connections(kind="inet")
            if c.status == psutil.CONN_LISTEN
        }
    )
    assert listen == [("127.0.0.1", srv.port)]
    assert proc.children(recursive=True) == []  # one process: no reload supervisor, no extra workers

    cfg = worker.build_config(create_app(ToyPredictor()), "127.0.0.1", free_port())
    assert cfg.reload is False and cfg.workers == 1 and cfg.host == "127.0.0.1"
    assert cfg.access_log is True and cfg.proxy_headers is False
    for host in ("0.0.0.0", "localhost", "::1", "192.168.1.10"):
        port = free_port()
        with pytest.raises(worker.NotLoopback):
            worker.serve(ToyPredictor(), host, port)
        assert not _accepting(port)
    for extra in (["--host", "0.0.0.0"], ["--loader", "x:y"], ["--reload"]):  # no such options exist
        with pytest.raises(SystemExit) as info:
            worker.main(["--candidate", CANDIDATE, "--port", str(free_port()), *extra])
        assert info.value.code == 2

    marker = "S01-RAW-VALUE-" + uuid.uuid4().hex
    with srv.client() as c:
        assert c.get("/livez", headers={"host": "evil.example"}).status_code == 400  # DNS rebinding
        assert c.post(PREDICT, json={"records": [{"x": marker, "y": 1}]}).status_code == 422
        assert c.post(PREDICT, json=OK).status_code == 200

    # the port of the running worker: a second worker refuses at once, the first keeps serving
    second = toy_server(srv.port, wait=None)
    assert second.proc.wait(60) == worker.EXIT_PORT_IN_USE
    assert f"port {srv.port} on 127.0.0.1 is already in use" in second.log()
    with srv.client() as c:
        assert c.get("/livez").status_code == 200 and c.post(PREDICT, json=OK).status_code == 200

    # a port held by another process: the production worker refuses without touching it
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "pyproject.toml").write_text(
        '[project]\nname = "p"\nversion = "0"\n\n[tool.mlops-factory]\nroot = true\n', encoding="utf-8"
    )
    other_port = free_port()
    other = _foreign_listener(other_port)
    try:
        out = subprocess.run(
            _worker_cmd("--candidate", CANDIDATE),
            env={**os.environ, "FACTORY_PROJECT_ROOT": str(proj)},
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert out.returncode == 2 and "--port" in out.stderr  # an explicit port is required
        out = subprocess.run(
            _worker_cmd("--candidate", CANDIDATE, "--port", str(other_port)),
            env={**os.environ, "FACTORY_PROJECT_ROOT": str(proj)},
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert out.returncode == worker.EXIT_PORT_IN_USE, out.stderr
        assert f"port {other_port} on 127.0.0.1 is already in use" in out.stderr
        assert other.poll() is None and _banner(other_port) == b"other-process\n"
    finally:
        other.kill()
        other.wait()

    # SIGTERM stops the worker gracefully; access lines are logged, request bodies never
    assert _stop(srv.proc) == 0
    log = srv.log()
    assert '"POST /v1/predict HTTP/1.1" 200' in log and '"POST /v1/predict HTTP/1.1" 422' in log
    assert marker not in log
    assert not _accepting(srv.port)


# ------------------------------------------------------------------------------------ review regressions


def test_request_content_never_reaches_logs(toy_server: Callable[..., Server]) -> None:
    """Regression (S01 review, 2026-11-15): a lone-surrogate key made the 422 rendering fail and
    Uvicorn logged the chained traceback with `str(InvalidInput)`, i.e. request text."""
    srv = toy_server(echo=True, wait="ready")
    m = "S01-LEAK-" + uuid.uuid4().hex
    with srv.client() as c:

        def raw(body: str) -> httpx.Response:
            return c.post(PREDICT, content=body.encode(), headers={"content-type": "application/json"})

        # lone surrogate escapes in a record key, a top-level key, a value, a nested string: 400 JSON
        for template in (
            '{"records":[{"x":1,"y":2,"\\ud800MARK":3}]}',
            '{"records":[{"x":1,"y":2}],"\\udfffMARK":1}',
            '{"records":[{"x":"\\ud800MARK","y":2}]}',
            '{"records":[{"x":1,"y":2,"MARK":["a","\\udbff"]}]}',
        ):
            r = raw(template.replace("MARK", m))
            assert r.status_code == 400 and r.headers["content-type"] == "application/json", r.text
            assert r.json()["error"] == "invalid_json" and "lone surrogate" in r.json()["detail"]
            assert m not in r.text
        # a valid surrogate pair is a normal key (an unexpected field)
        r = raw('{"records":[{"x":1,"y":2,"\\ud83d\\ude00":3}]}')
        assert r.status_code == 422 and r.json()["errors"][0]["field"] == "\U0001f600"

        # the marker as a key: 422 naming the field, as ASCII JSON
        r = c.post(PREDICT, json={"records": [{"x": 1, "y": 2, m: 3}]})
        assert r.status_code == 422 and r.json()["errors"][0]["field"] == m and r.content.isascii()
        # an untrusted predictor quoting the value (with a lone surrogate) in its error text
        r = c.post(PREDICT, json={"records": [{"x": m, "y": 2}]})
        assert r.status_code == 422 and r.headers["content-type"] == "application/json"
        assert r.content.isascii() and r.json()["errors"][0]["error"].endswith("\udfff")
        # a predictor exception quoting the record: 500 without its text
        r = c.post(PREDICT, json={"records": [{"x": 42, "y": m}]})
        assert r.status_code == 500 and r.json()["error"] == "inference_failed" and m not in r.text
        # client-chosen URL text: a query string and an unknown path
        assert c.post(f"{PREDICT}?q={m}", json=OK).status_code == 200
        assert c.get(f"/{m}").status_code == 404
        assert c.post(PREDICT, json=OK).status_code == 200  # still healthy

    assert _stop(srv.proc) == 0
    log = srv.log()
    assert m not in log and "Traceback" not in log and "InvalidInput" not in log
    assert '"POST /v1/predict HTTP/1.1" 400' in log and '"POST /v1/predict HTTP/1.1" 422' in log
    assert '"GET /<other> HTTP/1.1" 404' in log
    assert re.search(r"inference failed \(request [0-9a-f]+\): ValueError", log)


def test_timed_out_request_is_never_recorded() -> None:
    """Regression (S01 review, 2026-11-15): a 504 was later recorded as a success by the recorder."""

    class Recorder:
        def __init__(self, delay: float = 0.0) -> None:
            self.delay = delay
            self.outcomes: list[Any] = []
            self.lock = threading.Lock()

        def record(self, outcome: Any) -> None:
            time.sleep(self.delay)
            with self.lock:
                self.outcomes.append(outcome)

    def client(app: Any) -> TestClient:
        return TestClient(app, base_url="http://127.0.0.1")

    # the reviewer's case: 1 s inference, 0.2 s timeout
    rec = Recorder()
    app = create_app(ToyPredictor(CANDIDATE, delay_s=1.0), warm_up=False, timeout_s=0.2, recorder=rec)
    with client(app) as c:
        r = c.post(PREDICT, json=OK)
        assert r.status_code == 504 and r.json()["error"] == "timeout"
        _wait_until(lambda: app.state.serving.slots.in_use == 0)  # the thread has finished
    assert rec.outcomes == []

    # inference in time, recording slower than the timeout: the request waits for the record
    rec = Recorder(delay=0.5)
    app = create_app(ToyPredictor(CANDIDATE), warm_up=False, timeout_s=0.2, recorder=rec)
    with client(app) as c:
        r = c.post(PREDICT, json=OK, headers={"X-Request-ID": "req-slow-record"})
        assert r.status_code == 200
    [outcome] = rec.outcomes
    assert outcome.request_id == "req-slow-record" and outcome.predictions == r.json()["predictions"]

    # inference times around the timeout: recorded exactly the requests answered 200, once each
    class Jitter(ToyPredictor):
        def predict(self, recs: Any) -> list[dict[str, Any]]:
            time.sleep(recs[0]["x"])
            return super().predict(recs)

    rec = Recorder()
    app = create_app(Jitter(CANDIDATE), warm_up=False, timeout_s=0.15, max_concurrency=64, recorder=rec)
    answered: dict[str, int] = {}
    with client(app) as c:
        for i, x in enumerate([0.02, 0.14, 0.15, 0.16, 0.4] * 6):
            rid = f"req-jitter-{i}"
            r = c.post(PREDICT, json={"records": [{"x": x, "y": 1.0}]}, headers={"X-Request-ID": rid})
            answered[rid] = r.status_code
        _wait_until(lambda: app.state.serving.slots.in_use == 0)
    assert set(answered.values()) == {200, 504}
    recorded = [o.request_id for o in rec.outcomes]
    assert len(recorded) == len(set(recorded))
    assert set(recorded) == {rid for rid, status in answered.items() if status == 200}


# ------------------------------------------------------------------------------------ S02 seam


def test_record_seam_and_output_guards() -> None:
    """In-process: an unrecordable prediction is withheld (503); invalid outputs are 500."""

    class Recorder:
        def __init__(self, fail: bool) -> None:
            self.fail = fail
            self.outcomes: list[Any] = []

        def record(self, outcome: Any) -> None:
            if self.fail:
                raise OSError("disk full")
            self.outcomes.append(outcome)

    records = [{"x": 1.5, "y": 2}, {"x": -3, "y": 1}]
    good = Recorder(fail=False)
    app = create_app(ToyPredictor(CANDIDATE), warm_up=False, recorder=good)
    with TestClient(app, base_url="http://127.0.0.1") as c:
        r = c.post(PREDICT, json={"records": records}, headers={"X-Request-ID": "req-seam-1"})
        assert r.status_code == 200
        [outcome] = good.outcomes
        assert outcome.request_id == "req-seam-1" and outcome.candidate == CANDIDATE
        assert outcome.input_digest == digest_json(records) and outcome.n_records == 2
        assert outcome.predictions == r.json()["predictions"] and not hasattr(outcome, "records")

    bad = Recorder(fail=True)
    with TestClient(
        create_app(ToyPredictor(CANDIDATE), warm_up=False, recorder=bad), base_url="http://127.0.0.1"
    ) as c:
        r = c.post(PREDICT, json={"records": records})
        assert r.status_code == 503 and r.json()["error"] == "record_unavailable"
        assert "predictions" not in r.json()

    class Broken(ToyPredictor):
        mode = "nan"

        def predict(self, recs: Any) -> list[dict[str, Any]]:
            out = super().predict(recs)
            if self.mode == "nan":
                out[0]["score"] = float("nan")
            elif self.mode == "short":
                out = out[:-1]
            else:
                raise KeyError("secret-looking input value")
            return out

    broken = Broken(CANDIDATE)
    with TestClient(create_app(broken, warm_up=False), base_url="http://127.0.0.1") as c:
        for mode, code in (
            ("nan", "invalid_prediction"),
            ("short", "invalid_prediction"),
            ("raise", "inference_failed"),
        ):
            broken.mode = mode
            r = c.post(PREDICT, json={"records": records})
            assert r.status_code == 500 and r.json()["error"] == code and "predictions" not in r.json()
            assert "secret-looking" not in r.text
