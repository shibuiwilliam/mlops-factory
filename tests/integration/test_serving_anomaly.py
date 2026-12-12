"""S01 scenario 7: a frozen anomaly candidate (U01) served by the production worker over HTTP.

Added by the orchestrator at U01 integration (the S01 tests use ToyPredictor). The project is a
temporary copy built from synthetic fixture readings (structure checks only, never performance
evidence).
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import pandas as pd

from mlops_factory.cases.anomaly_demo import features as ft
from mlops_factory.cases.anomaly_demo.candidate import freeze_candidate, load_frozen
from mlops_factory.paths import FactoryPaths
from mlops_factory.testing import anomaly_demo as anomaly_project


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    return [
        {c: (str(v) if c == ft.TYPE_COLUMN else float(v)) for c, v in row.items()}
        for row in frame.loc[:, list(ft.INPUT_COLUMNS)].to_dict(orient="records")
    ]


def _wait_ready(
    client: httpx.Client, proc: subprocess.Popen[bytes], timeout: float = 180.0
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        assert proc.poll() is None, f"worker exited early with {proc.returncode}"
        try:
            r = client.get("/readyz")
            if r.status_code == 200:
                body: dict[str, Any] = r.json()
                return body
        except httpx.TransportError:
            pass
        time.sleep(0.2)
    raise AssertionError("worker did not become ready")


def test_anomaly_candidate_served_over_http(tmp_path: Path) -> None:
    root = anomaly_project.make_project(tmp_path)
    anomaly_project.stage_inputs(root)
    store = anomaly_project.local_store(root)
    anomaly_project.train(root, store)
    fc = freeze_candidate(root, "iforest", store, request_id="req-s01-s7", budget_reservation_id="res-s01-s7")
    paths = FactoryPaths(root)
    local = load_frozen(paths, fc.digest)
    dev = pd.read_parquet(anomaly_project.work(root) / "features" / "dev.parquet")
    records = _records(dev.head(200))
    expected = local.predict(records)

    port = _free_port()
    log = tmp_path / "worker.log"
    cmd = [sys.executable, "-m", "mlops_factory.serving.worker"]
    cmd += ["--candidate", fc.digest, "--port", str(port)]
    with log.open("wb") as fh:
        proc = subprocess.Popen(
            cmd, stdout=fh, stderr=subprocess.STDOUT, env={**os.environ, "FACTORY_PROJECT_ROOT": str(root)}
        )
    try:
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", trust_env=False, timeout=60.0) as client:
            ready = _wait_ready(client, proc)
            assert ready["candidate"] == fc.digest and ready["case"] == "anomaly_demo"
            assert ready["model_version"] == fc.manifest.run.mlflow_model_version
            assert isinstance(ready["model_version"], int)

            r = client.post("/v1/predict", json={"records": records})
            assert r.status_code == 200, r.text
            body = r.json()
            assert body["candidate"] == fc.digest
            assert body["predictions"] == expected  # same Predictor, same bytes: identical floats
            assert {"anomaly_score", "threshold", "review_recommended"} == set(body["predictions"][0])

            # the anomaly Predictor's validation is what the server enforces
            bad = dict(records[0], Type="ZZMARKER7")  # an unknown machine type
            r = client.post("/v1/predict", json={"records": [bad]})
            assert r.status_code == 422 and r.json()["errors"][0]["field"] == ft.TYPE_COLUMN
            missing = {k: v for k, v in records[0].items() if k != ft.TYPE_COLUMN}
            assert client.post("/v1/predict", json={"records": [missing]}).status_code == 422
    finally:
        proc.terminate()
        try:
            code = proc.wait(20)
        except subprocess.TimeoutExpired:
            proc.kill()
            code = proc.wait(10)
    assert code == 0, log.read_text()[-2000:]
    assert "ZZMARKER7" not in log.read_text()  # request values are not logged
