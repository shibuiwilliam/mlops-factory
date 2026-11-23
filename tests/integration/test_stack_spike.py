"""B02: the locked stack works offline on this Mac (sklearn/skops, MLflow+SQLite,
PyTorch CPU, safetensors weights). Requires the weights prefetched by B02/D01."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
WEIGHTS = ROOT / ".factory/models"


@pytest.mark.slow
@pytest.mark.timeout(1500)
@pytest.mark.parametrize(
    "step", ["sklearn_skops", "mlflow_registry", "torch_cpu", "weights_vision", "weights_nlp"]
)
def test_spike_step_offline(step: str, tmp_path: Path) -> None:
    if step.startswith("weights") and not any(WEIGHTS.glob("*/model.safetensors")):
        pytest.fail("pinned weights missing: run `make fetch CASE=all` (D01) first")
    out = tmp_path / "spike.json"
    env = dict(os.environ, HF_HUB_OFFLINE="1")
    proc = subprocess.run(
        [sys.executable, "-m", "mlops_factory.spike", step, "--out", str(out)],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=1200,
    )
    rep = json.loads(out.read_text())
    res = rep["steps"][step]
    assert proc.returncode == 0 and res["ok"], res.get("error")
    if step == "mlflow_registry":
        r = res["result"]
        assert r["pinned_version_stable"] and r["alias_after_move"] != r["alias_initial"]
        assert r["runs_found_by_tag"] == 1
    if step == "torch_cpu":
        assert res["result"]["cpu_repeat_identical_loss"] is True
    if step == "sklearn_skops":
        assert all(v["roundtrip_identical"] for v in res["result"].values())
    if step == "weights_nlp":
        assert res["result"]["dim"] == 384


@pytest.mark.slow
@pytest.mark.timeout(1800)
def test_empty_venv_rebuilds_from_lock_only(tmp_path: Path) -> None:
    """`uv sync --frozen` into an empty environment, offline from the uv cache."""
    venv = tmp_path / "venv"
    env = {k: v for k, v in os.environ.items() if k not in {"VIRTUAL_ENV"}}
    env["UV_PROJECT_ENVIRONMENT"] = str(venv)
    sync = subprocess.run(
        ["uv", "sync", "--frozen", "--offline", "--no-install-project", "--all-groups"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=1200,
    )
    assert sync.returncode == 0, sync.stderr[-3000:]
    imp = subprocess.run(
        [
            str(venv / "bin/python"),
            "-c",
            "import pydantic, sklearn, skops, mlflow, temporalio, duckdb, torch, timm, "
            "sentence_transformers, evidently, pandas; assert pandas.__version__.startswith('2.')",
        ],
        capture_output=True,
        text=True,
        timeout=1200,
    )
    assert imp.returncode == 0, imp.stderr[-3000:]
