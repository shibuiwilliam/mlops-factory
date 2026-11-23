"""G02-S10: `factory acceptance` through the real CLI (added by the orchestrator at integration).

The temporary anomaly project is built from synthetic fixture readings: under the decided v2
contract its holdout is too small, so the verdict is `inconclusive`; the check is structural
(stored report, idempotent resend, refusal codes, nothing row-level printed).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

from mlops_factory.cases.anomaly.candidate import freeze_candidate
from mlops_factory.interfaces.evaluation import load_report
from mlops_factory.paths import FactoryPaths
from mlops_factory.testing import anomaly as anomaly_project


def _cli(root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "mlops_factory.cli.main", *args],
        cwd=root,
        env={**os.environ, "FACTORY_PROJECT_ROOT": str(root)},
        capture_output=True,
        text=True,
        timeout=600,
    )


def test_acceptance_cli_prints_the_development_view_only(tmp_path: Path) -> None:
    root = anomaly_project.make_project(tmp_path)
    anomaly_project.stage_inputs(root)
    store = anomaly_project.local_store(root)
    anomaly_project.train(root, store)
    fc = freeze_candidate(root, "baseline", store, request_id="req-cli", budget_reservation_id="res-cli")
    paths = FactoryPaths(root)

    out = _cli(root, "acceptance", "--case", "anomaly", "--candidate", fc.digest, "--request-id", "req-cli")
    assert out.returncode == 0, out.stderr[-3000:]
    view = json.loads(out.stdout)
    assert view["state"] == "completed" and view["candidate"] == fc.digest
    assert view["verdict"] in {"pass", "fail", "inconclusive"} and view["isolation"] == "native_logical"
    report = load_report(paths, view["report"])  # stored, digest re-checked
    assert report.candidate == fc.digest and report.verdict == view["verdict"]

    # nothing row-level reaches the development loop: no row ids, no per-row fields
    acc_ids = pd.read_parquet(
        paths.operator / "acceptance" / "anomaly" / "acceptance.parquet", columns=["row_id"]
    )
    printed = out.stdout + out.stderr
    assert not any(str(r) in printed for r in acc_ids["row_id"].astype(str) if len(str(r)) >= 6)
    assert "row_id" not in printed and "Machine failure" not in printed

    # a resend returns the same stored report (one logical evaluation)
    again = _cli(root, "acceptance", "--case", "anomaly", "--candidate", fc.digest, "--request-id", "req-cli")
    assert again.returncode == 0 and json.loads(again.stdout)["report"] == view["report"]

    # an unknown candidate is refused with a reason code; the wrong case is a usage error
    unknown = "sha256:" + "0" * 64
    bad = _cli(root, "acceptance", "--candidate", unknown, "--request-id", "req-cli")
    assert bad.returncode == 1 and json.loads(bad.stdout)["state"] == "refused"
    wrong = _cli(root, "acceptance", "--case", "fraud", "--candidate", fc.digest, "--request-id", "req-cli")
    assert wrong.returncode == 64
