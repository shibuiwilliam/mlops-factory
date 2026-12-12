"""Temporary forecast projects for tests and `make smoke CASE=forecast` (U03).

The data is the synthetic Bike Sharing look-alike of `testing.fixtures.forecast` (structure checks only,
never performance evidence), re-dated onto the replay window around the contract cutoffs
(train < 2012-05-01 <= dev) with a calendar that follows the dataset's conventions (weekday Sunday = 0,
`yr` = year - 2011, working day = weekday 1..5 and not a holiday, one holiday). A few hours are removed
on purpose so that the split has missing targets:
- `WEEK_BOUNDARY_GAP`: Sunday 22:00 .. Monday 01:00 in dev (lags across a week boundary);
- `TRAIN_GAPS`: the last train hour (the first dev origin lacks its 1h lag across the split boundary)
  and the same Monday hour one and two weeks earlier (one dev origin lacks both seasonal lags).
Runs are recorded to a local MLflow SQLite file.
"""

from __future__ import annotations

import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from mlops_factory.canonical import digest_file
from mlops_factory.contracts.manifests import DataManifest, FileEntry, SourceRef
from mlops_factory.data.build import build_case
from mlops_factory.paths import FactoryPaths
from mlops_factory.pipelines import stage
from mlops_factory.pipelines.runner import case_params, render
from mlops_factory.testing import fixtures
from mlops_factory.tracking.mlflow_adapter import MlflowTracking

ROOT = Path(__file__).resolve().parents[3]  # repository root (src layout)
CASE = "forecast_demo"
START = pd.Timestamp("2012-03-12 00:00")  # a Monday; train has 50 days, dev 41 days (>= 30 day blocks)
HOURS = 91 * 24
HOLIDAYS = ("2012-05-28",)  # Memorial Day (a Monday): holiday = 1, workingday = 0
WEEK_BOUNDARY_GAP = tuple(
    pd.Timestamp(t) for t in ("2012-05-13 22:00", "2012-05-13 23:00", "2012-05-14 00:00", "2012-05-14 01:00")
)
TRAIN_GAPS = tuple(pd.Timestamp(t) for t in ("2012-04-30 23:00", "2012-04-30 05:00", "2012-04-23 05:00"))
PKG = "src/mlops_factory/cases/forecast_demo"
GENERIC = (
    "pyproject.toml",
    "uv.lock",
    "src/mlops_factory/pipelines/stage.py",
    "src/mlops_factory/data/validate.py",
)
SMOKE_REQUESTS = 48


def _season(ts: pd.Series) -> np.ndarray:
    """Approximate astronomical seasons of the dataset (1: from Dec 21, 2: Mar 21, 3: Jun 21, 4: Sep 23)."""
    md = ts.dt.month * 100 + ts.dt.day
    return np.select([md >= 1221, md >= 923, md >= 621, md >= 321], [1, 4, 3, 2], default=1).astype(int)


def core_params() -> dict[str, Any]:
    """The committed forecast params without the booster sections (M03: in-process tests use no booster)."""
    p = case_params(CASE)
    for name in ("xgboost", "lightgbm"):
        p["train"].pop(name, None)
    return p


def fixture_hours(
    *,
    hours: int = HOURS,
    seed: int = fixtures.SEED,
    drop: tuple[pd.Timestamp, ...] = (*TRAIN_GAPS, *WEEK_BOUNDARY_GAP),
) -> pd.DataFrame:
    """The fixture rows in the `hour.csv` layout, re-dated to start at `START`, minus `drop`."""
    h = fixtures.forecast(hours=hours, seed=seed)
    old = pd.to_datetime(h["dteday"]) + pd.to_timedelta(h["hr"], unit="h")
    ts = old + (START - pd.Timestamp("2011-01-01"))
    out = h.copy()
    out["dteday"] = ts.dt.strftime("%Y-%m-%d")
    out["hr"] = ts.dt.hour.astype(int)
    out["mnth"] = ts.dt.month.astype(int)
    out["yr"] = (ts.dt.year - 2011).astype(int)
    out["weekday"] = ((ts.dt.dayofweek + 1) % 7).astype(int)
    out["holiday"] = out["dteday"].isin(HOLIDAYS).astype(int)
    out["workingday"] = ((out["weekday"] >= 1) & (out["weekday"] <= 5) & (out["holiday"] == 0)).astype(int)
    out["season"] = _season(ts)
    keep = ~ts.isin(pd.DatetimeIndex(drop))
    return out.loc[keep].reset_index(drop=True)


def make_project(
    base: Path, *, hours: int = HOURS, seed: int = fixtures.SEED, boosters: bool = False
) -> Path:
    """A project root with the fixture hours as the `bike-sharing` asset and its D02 split."""
    from mlops_factory.cases.forecast_demo import STAGE_DEPS

    root = base / "proj"
    package = {str(p.relative_to(ROOT)) for p in (ROOT / PKG).glob("*.py")}
    shared = {rel for deps in STAGE_DEPS.values() for rel in deps if rel.startswith("src/")}
    for rel in (*GENERIC, *sorted(package | shared)):  # the stages' code deps (stage cache key, code digest)
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / rel, root / rel)
    shutil.copytree(ROOT / "contracts" / "cases" / CASE, root / "contracts" / "cases" / CASE)
    paths = FactoryPaths(root).ensure()
    raw = paths.raw / "bike-sharing" / "extracted" / "hour.csv"
    raw.parent.mkdir(parents=True)
    fixture_hours(hours=hours, seed=seed).to_csv(raw, **fixtures.CSV_KW)
    man = DataManifest(
        schema_version="factory.manifest.data/v1",
        asset_id="bike-sharing",
        kind="fixture",
        case=CASE,
        source=SourceRef(
            url="fixture://mlops_factory.testing.fixtures.forecast",
            license="generated test data (this project)",
            publisher="mlops-factory",
            generator=f"fixtures.forecast/hours={hours}/seed={seed}/redated={START.date()}",
        ),
        files=[FileEntry(path="extracted/hour.csv", digest=digest_file(raw), bytes=raw.stat().st_size)],
        created_at=datetime(2026, 11, 14, tzinfo=UTC),
    )
    (paths.data / "manifests").mkdir(parents=True, exist_ok=True)
    (paths.data / "manifests" / "bike-sharing.manifest.json").write_text(man.model_dump_json(indent=1))
    build_case(root, CASE)
    render(root, CASE, case_params(CASE) if boosters else core_params())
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
    from mlops_factory.cases.forecast_demo import pipeline as fp

    out: dict[str, dict[str, Any]] = fp.train(root, work(root), params(root), tracking=store)
    fp.predict_dev(root, work(root), params(root))
    return out


def split_frame(root: Path, split: str) -> pd.DataFrame:
    return pd.read_parquet(FactoryPaths(root).data / "splits" / CASE / f"{split}.parquet")


def dev_requests(root: Path, limit: int | None = None) -> tuple[list[str], list[dict[str, Any]]]:
    """Row ids and F1–F3 requests of the evaluable dev hours (agent-side builder, split data only)."""
    from mlops_factory.cases.forecast_demo import builder
    from mlops_factory.cases.forecast_demo import features as ft

    train_df, dev_df = split_frame(root, "train"), split_frame(root, "dev")
    grid = builder.series([train_df, dev_df])
    rows = ft.origins(dev_df)
    if limit is not None:
        rows = rows.head(limit)
    return rows["row_id"].astype(str).tolist(), builder.build_requests(grid, rows[ft.TS])


def run_smoke(base: Path) -> dict[str, Any]:
    """`make smoke CASE=forecast`: fixture project -> validate/split/features -> train both models ->
    dev predictions -> freeze -> verified load through the serving loader -> predict on requests built
    by the F1–F3 builder, which must equal the dev prediction file. Structure check only: the numbers
    come from synthetic data and are never performance evidence."""
    from mlops_factory.cases.forecast_demo import MODELS
    from mlops_factory.cases.forecast_demo.candidate import freeze_candidate
    from mlops_factory.serving.loader import load_predictor

    root = make_project(base)
    stage_inputs(root)
    store = local_store(root)
    docs = train(root, store)
    paths = FactoryPaths(root)
    ids, requests = dev_requests(root, SMOKE_REQUESTS)
    out: dict[str, Any] = {"case": CASE, "data": "synthetic fixture (not performance evidence)", "models": {}}
    for model in MODELS:
        fc = freeze_candidate(root, model, store, request_id="req-smoke", budget_reservation_id="res-smoke")
        loaded = load_predictor(paths, fc.digest)
        preds = loaded.predictor.predict(requests)
        dev = pd.read_parquet(work(root) / "predictions" / model / "dev.parquet").set_index("row_id")
        expected = dev.loc[ids, "prediction"].tolist()
        if [p["prediction"] for p in preds] != expected or loaded.predictor.predict(requests) != preds:
            raise RuntimeError(f"{model}: predictions on built requests differ from the dev prediction file")
        out["models"][model] = {
            "mlflow_run_id": docs[model]["mlflow_run_id"],
            "candidate": fc.digest,
            "model_version": fc.manifest.run.mlflow_model_version,
            "predicted": len(preds),
            "fallback": sum(bool(p["fallback"]) for p in preds),
            "dev_mae_status": docs[model]["dev_metrics"]["mae"]["status"],
        }
    return out
