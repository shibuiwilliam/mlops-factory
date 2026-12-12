"""G01-S10: `factory eval propose-thresholds` drafts thresholds from dev predictions only.

Added by the orchestrator at G01 integration. Runs the real CLI on a temporary anomaly project
built from synthetic fixture readings (the numbers are structure checks, not evidence).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from mlops_factory.cases.anomaly_demo.evaldata import EvalDataError, slice_masks
from mlops_factory.contracts.contracts import EvaluationContract
from mlops_factory.contracts.registry import load_document
from mlops_factory.testing import anomaly_demo as anomaly_project

ROOT = Path(__file__).resolve().parents[2]


def _cli(root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "mlops_factory.cli.main", *args],
        cwd=root,
        env={**os.environ, "FACTORY_PROJECT_ROOT": str(root)},
        capture_output=True,
        text=True,
        timeout=600,
    )


def test_propose_thresholds_from_dev_predictions(tmp_path: Path) -> None:
    root = anomaly_project.make_project(tmp_path)
    anomaly_project.stage_inputs(root)
    anomaly_project.train(root, anomaly_project.local_store(root))
    contracts_before = {p: p.read_bytes() for p in (root / "contracts").rglob("*") if p.is_file()}

    out = _cli(root, "eval", "propose-thresholds", "--case", "anomaly_demo", "--model", "baseline")
    assert out.returncode == 0, out.stderr[-3000:]
    doc = json.loads(out.stdout)
    draft = root / doc["draft"]
    assert draft.is_file() and draft.is_relative_to(
        root / ".factory" / "reports" / "evaluation" / "anomaly_demo"
    )
    assert doc["status"] == "draft" and doc["requires_confirmation_by"] == "evaluation_owner"
    assert doc["source_split"] == "dev" and doc["dev_rows_checked"] is True
    assert doc["metric"]["name"] == "average_precision"
    assert set(doc["proposed"]) == {"absolute_floor", "min_improvement", "non_inferiority_margin", "slices"}
    assert set(doc["proposed"]["slices"]) == {"type_l", "type_m", "type_h"}
    # aggregates only: no row ids, labels or scores in the draft
    text = draft.read_text()
    dev = pd.read_parquet(root / ".factory/data/splits/anomaly_demo/dev.parquet", columns=["row_id"])
    assert not any(str(r) in text for r in dev["row_id"].head(50) if len(str(r)) > 6)
    assert "row_id" not in text
    # the contracts are untouched
    assert {p: p.read_bytes() for p in (root / "contracts").rglob("*") if p.is_file()} == contracts_before


def test_slice_definitions_are_parsed_not_evaluated() -> None:
    contract = load_document(ROOT / "contracts/cases/anomaly_demo/evaluation.yaml", expect=EvaluationContract)
    assert isinstance(contract, EvaluationContract)
    frame = pd.DataFrame({"Type": ["L", "M", "H", "L"]})
    masks = slice_masks(contract, frame)
    assert masks["type_l"].tolist() == [True, False, False, True]
    assert masks["type_h"].tolist() == [False, False, True, False]
    for bad in ("__import__('os').system('true')", "Type == 'L' or True", "UDI == '1'", "Type != 'L'"):
        spec = contract.slices[0].model_copy(update={"definition": bad})
        with pytest.raises(EvalDataError, match="unsupported definition"):
            slice_masks(contract.model_copy(update={"slices": [spec]}), frame)
