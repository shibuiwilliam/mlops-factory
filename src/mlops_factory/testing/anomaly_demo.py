"""Temporary anomaly projects for tests (U01 scenarios, S01 scenario 7, later S02–S05).

Moved out of tests/integration/test_anomaly.py at U01 integration so serving tests reuse the
same builder. The data is the synthetic AI4I look-alike of `testing.fixtures` (structure checks
only, never performance evidence); runs are recorded to a local MLflow SQLite file.
"""

from __future__ import annotations

import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from mlops_factory.canonical import digest_file
from mlops_factory.contracts.manifests import DataManifest, FileEntry, SourceRef
from mlops_factory.data.build import build_case
from mlops_factory.paths import FactoryPaths
from mlops_factory.pipelines import stage
from mlops_factory.pipelines.runner import render
from mlops_factory.testing import fixtures
from mlops_factory.tracking.mlflow_adapter import MlflowTracking

ROOT = Path(__file__).resolve().parents[3]  # repository root (src layout)
CASE = "anomaly_demo"
N_ROWS = 600
PKG = "src/mlops_factory/cases/anomaly_demo"
GENERIC = (
    "pyproject.toml",
    "uv.lock",
    "src/mlops_factory/pipelines/stage.py",
    "src/mlops_factory/data/validate.py",
    "src/mlops_factory/evaluation/metrics.py",  # a train dependency (cases/anomaly_demo STAGE_DEPS)
)


def make_project(base: Path, *, n: int = N_ROWS, seed: int = fixtures.SEED) -> Path:
    """A project root with the fixture readings as the `ai4i2020` asset and its D02 split."""
    root = base / "proj"
    for rel in (*GENERIC, *sorted(str(p.relative_to(ROOT)) for p in (ROOT / PKG).glob("*.py"))):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / rel, root / rel)
    shutil.copytree(ROOT / "contracts" / "cases" / CASE, root / "contracts" / "cases" / CASE)
    paths = FactoryPaths(root).ensure()
    raw = paths.raw / "ai4i2020" / "extracted" / "ai4i2020.csv"
    raw.parent.mkdir(parents=True)
    fixtures.anomaly(n=n, seed=seed).to_csv(raw, **fixtures.CSV_KW)
    man = DataManifest(
        schema_version="factory.manifest.data/v1",
        asset_id="ai4i2020",
        kind="fixture",
        case=CASE,
        source=SourceRef(
            url="fixture://mlops_factory.testing.fixtures.anomaly",
            license="generated test data (this project)",
            publisher="mlops-factory",
            generator=f"fixtures.anomaly/n={n}/seed={seed}",
        ),
        files=[FileEntry(path="extracted/ai4i2020.csv", digest=digest_file(raw), bytes=raw.stat().st_size)],
        created_at=datetime(2026, 11, 14, tzinfo=UTC),
    )
    (paths.data / "manifests").mkdir(parents=True, exist_ok=True)
    (paths.data / "manifests" / "ai4i2020.manifest.json").write_text(man.model_dump_json(indent=1))
    build_case(root, CASE)
    render(root, CASE)
    return root


def params(root: Path) -> dict[str, Any]:
    return stage._params(root, CASE)


def work(root: Path) -> Path:
    return FactoryPaths(root).work / CASE


def stage_inputs(root: Path) -> None:
    """validate -> split -> features, in-process (the same functions the pipeline stages run)."""
    w, p = work(root), params(root)
    w.mkdir(parents=True, exist_ok=True)
    for name in ("validate", "split", "features"):
        getattr(stage, f"stage_{name}")(root, CASE, w, p)


def local_store(root: Path) -> MlflowTracking:
    return MlflowTracking.local(FactoryPaths(root).mlflow)


def train(root: Path, store: MlflowTracking) -> dict[str, dict[str, Any]]:
    from mlops_factory.cases.anomaly_demo import pipeline as ap

    out: dict[str, dict[str, Any]] = ap.train(root, work(root), params(root), tracking=store)
    ap.predict_dev(root, work(root), params(root))
    return out


def run_smoke(base: Path) -> dict[str, Any]:
    """`make smoke CASE=anomaly`: fixture project → validate/split/features → train both models →
    dev predictions → freeze → verified load through the serving loader → predict. Structure check
    only: the numbers come from synthetic data and are never performance evidence."""
    from mlops_factory.cases.anomaly_demo import MODELS
    from mlops_factory.cases.anomaly_demo import features as ft
    from mlops_factory.cases.anomaly_demo.candidate import freeze_candidate
    from mlops_factory.serving.loader import load_predictor

    root = make_project(base)
    stage_inputs(root)
    store = local_store(root)
    docs = train(root, store)
    paths = FactoryPaths(root)
    import pandas as pd

    dev = pd.read_parquet(work(root) / "features" / "dev.parquet").head(32)
    records = [
        {c: (str(v) if c == ft.TYPE_COLUMN else float(v)) for c, v in row.items()}
        for row in dev.loc[:, list(ft.INPUT_COLUMNS)].to_dict(orient="records")
    ]
    out: dict[str, Any] = {"case": CASE, "data": "synthetic fixture (not performance evidence)", "models": {}}
    for model in MODELS:
        fc = freeze_candidate(root, model, store, request_id="req-smoke", budget_reservation_id="res-smoke")
        loaded = load_predictor(paths, fc.digest)
        preds = loaded.predictor.predict(records)
        if len(preds) != len(records) or loaded.predictor.predict(records) != preds:
            raise RuntimeError(f"{model}: predictions are not one-per-record and deterministic")
        out["models"][model] = {
            "mlflow_run_id": docs[model]["mlflow_run_id"],
            "candidate": fc.digest,
            "model_version": fc.manifest.run.mlflow_model_version,
            "predicted": len(preds),
            "review_recommended": sum(bool(p["review_recommended"]) for p in preds),
        }
    return out
