"""H07: under pytest-xdist each worker gets an equal share of the cores for the numeric libraries."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)
PROBE = (
    "import importlib.util, json, os, sys\n"
    "spec = importlib.util.spec_from_file_location('c', sys.argv[1])\n"
    "mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)\n"
    f"print(json.dumps({{k: os.environ.get(k) for k in {VARS!r}}}))\n"
)


def _env_after_conftest(extra: dict[str, str]) -> dict[str, str | None]:
    env = {"PATH": "/usr/bin:/bin", "HOME": str(Path.home()), "FACTORY_NO_NETWORK": "1", **extra}
    out = subprocess.run(
        [sys.executable, "-c", PROBE, str(ROOT / "tests" / "conftest.py")],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert out.returncode == 0, out.stderr[-2000:]
    result: dict[str, str | None] = json.loads(out.stdout.strip().splitlines()[-1])
    return result


def test_xdist_workers_get_an_equal_share_and_user_values_are_kept() -> None:
    share = str(max(1, (os.cpu_count() or 1) // 8))
    assert set(_env_after_conftest({"PYTEST_XDIST_WORKER_COUNT": "8"}).values()) == {share}
    kept = _env_after_conftest({"PYTEST_XDIST_WORKER_COUNT": "8", "OMP_NUM_THREADS": "5"})
    assert kept["OMP_NUM_THREADS"] == "5" and kept["MKL_NUM_THREADS"] == share
    # without xdist (one process) nothing is limited
    assert set(_env_after_conftest({}).values()) == {None}
