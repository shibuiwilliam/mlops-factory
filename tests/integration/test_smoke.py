"""U01-S8: `make smoke CASE=anomaly` runs the small-fixture vertical path through the real CLI.

Added by the orchestrator at U01 integration (docs/design/11-commands.md). The fixture is
synthetic: the check is structural (every stage ran, both candidates froze and loaded through
the serving loader, one prediction per record), never a performance claim.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_smoke_anomaly_runs_end_to_end(tmp_path: Path) -> None:
    env = {**os.environ, "FACTORY_PROJECT_ROOT": str(ROOT), "TMPDIR": str(tmp_path)}
    out = subprocess.run(
        [
            sys.executable,
            "-m",
            "mlops_factory.cli.main",
            "smoke",
            "--case",
            "anomaly_demo",
            "--profile",
            "lite",
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert out.returncode == 0, out.stderr[-3000:]
    report = json.loads(out.stdout[out.stdout.index("{") :])
    assert report["case"] == "anomaly_demo" and "not performance evidence" in report["data"]
    assert set(report["models"]) == {"baseline", "iforest"}
    for model in report["models"].values():
        assert model["candidate"].startswith("sha256:") and isinstance(model["model_version"], int)
        assert model["predicted"] == 32 and 0 <= model["review_recommended"] <= 32
    assert list(tmp_path.iterdir()) == []  # the temporary project was removed
